import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from tests.test_headless import json_response, message, model_endpoint
from tests.test_retry_continuation import source_run

ROOT = Path(__file__).resolve().parents[1]


def test_live_gate_and_all_trial_outcomes(tmp_path: Path) -> None:
    source = source_run(tmp_path)
    ignored = ROOT / 'test_outputs'
    ignored.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ignored) as scratch, model_endpoint([
        (503, 'application/json', b'{}'), json_response(message('proposal')),
    ]) as (url, requests):
        config = tmp_path / 'config.toml'
        config.write_text((ROOT / 'examples/maya/local.toml').read_text()
                          .replace('http://127.0.0.1:8080/v1/responses', url)
                          .replace('replace-with-loaded-model-id', 'fixture')
                          .replace('MAYA_API_KEY', '').replace('stream = true', 'stream = false')
                          .replace('8192', '64000'))
        output = Path(scratch) / 'matrix'
        command = [sys.executable, '-m', 'examples.continuation_matrix', 'compare',
                   '--config', str(config), '--source-run', str(source), '--output', str(output),
                   '--scenario', 'proposal', '--conditions', 'none', '--repetitions', '2',
                   '--deadline-seconds', '15', '--max-jev-requests', '0']
        denied = subprocess.run(command, capture_output=True, cwd=ROOT)
        assert denied.returncode != 0 and requests == [] and not output.exists()
        ran = subprocess.run([*command, '--allow-model'], capture_output=True, cwd=ROOT)
        assert ran.returncode != 0
        trials = json.loads((output / 'trials.json').read_text())
        assert [row['execution'] for row in trials] == ['failed', 'completed']
        assert len(requests) == 2
        assert json.loads((output / 'trial-01/metrics.json').read_text())['model']['requests'][0]['status'] == 'provider_failure'
        repeated = subprocess.run([*command, '--allow-model'], capture_output=True, cwd=ROOT)
        assert repeated.returncode != 0 and len(requests) == 2


def test_deadline_reaps_docker_client_and_removes_only_its_container(tmp_path: Path) -> None:
    import os
    import time
    from unittest.mock import patch

    from examples.continuation_matrix import bounded
    from examples.retry_continuation import container_test

    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + """
import os
from pathlib import Path
import sys
import time

root = Path(__file__).parent
args = sys.argv[1:]
if args[0] == 'rm':
    (root / args[-1]).unlink(missing_ok=True)
else:
    name = args[args.index('--name') + 1] if '--name' in args else 'anonymous'
    (root / name).touch()
    (root / 'owned-name').write_text(name)
    (root / 'pid').write_text(str(os.getpid()))
    time.sleep(3)
    (root / 'late-write').touch()
""")
    docker.chmod(0o700)
    unrelated = tmp_path / 'unrelated-container'
    unrelated.touch()
    with patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}):
        start = time.monotonic()
        status = bounded(container_test, (tmp_path, ['-c', 'pass'], []), 2)
        elapsed = time.monotonic() - start
    assert status == 'deadline_exceeded' and elapsed < 3.5
    pid = int((tmp_path / 'pid').read_text())
    # Observe both immediate exit and absence of post-deadline work.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        alive = False
    else:
        alive = True
    time.sleep(2)
    assert not alive and not (tmp_path / 'late-write').exists()
    assert not (tmp_path / (tmp_path / 'owned-name').read_text()).exists()
    assert unrelated.exists()


def test_deadline_stops_term_ignoring_descendant_after_worker_exits(tmp_path: Path) -> None:
    import fcntl
    import os
    import time
    from unittest.mock import patch

    from examples.evaluation_worker import bounded, container_test

    helper = tmp_path / 'helper.py'
    helper.write_text("""
import fcntl
from pathlib import Path
import signal
import time

root = Path(__file__).parent
signal.signal(signal.SIGTERM, signal.SIG_IGN)
with (root / 'alive').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    (root / 'started').touch()
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if (root / 'returned').exists():
            (root / 'late-write').touch()
            break
        time.sleep(0.01)
""")
    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + """
from pathlib import Path
import subprocess
import sys
import time

if sys.argv[1] == 'run':
    subprocess.Popen([sys.executable, str(Path(__file__).with_name('helper.py'))],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(10)
""")
    docker.chmod(0o700)
    with patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}):
        assert bounded(container_test, (tmp_path, ['-c', 'pass'], []), 2) == 'deadline_exceeded'
    assert (tmp_path / 'started').exists()
    (tmp_path / 'returned').touch()
    # The kernel releases the lock on exit, even before an orphan's adopter reaps it.
    with (tmp_path / 'alive').open() as lock:
        deadline = time.monotonic() + 1
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise AssertionError('Evaluation helper still holds its lock after the trial deadline.')
                time.sleep(0.01)
    assert not (tmp_path / 'late-write').exists()


def record_evaluator_result(workspace: Path) -> None:
    from examples.evaluation_worker import container_test

    result = container_test(workspace, ['-c', 'pass'], [])
    (workspace / 'outcome.json').write_text(json.dumps([result.returncode, result.stderr]))


def test_attach_error_reclaims_container_and_preserves_result(tmp_path: Path) -> None:
    import os
    from unittest.mock import patch

    from examples.evaluation_worker import bounded

    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + """
from pathlib import Path
import sys

root = Path(__file__).parent
args = sys.argv[1:]
if args[0] == 'run':
    name = args[args.index('--name') + 1]
    (root / 'owned').write_text(name)
    (root / name).touch()
    sys.stderr.write('attach failed')
    raise SystemExit(1)
assert args[:2] == ['rm', '--force']
(root / args[2]).unlink()
""")
    docker.chmod(0o700)
    unrelated = tmp_path / 'unrelated-container'
    unrelated.touch()
    with patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}):
        assert bounded(record_evaluator_result, (tmp_path,), 10) == 'finished'
    assert json.loads((tmp_path / 'outcome.json').read_text()) == [1, 'attach failed']
    assert not (tmp_path / (tmp_path / 'owned').read_text()).exists()
    assert unrelated.exists()


def test_cleanup_failure_identifies_the_retained_container_lease(tmp_path: Path) -> None:
    import os
    import tempfile
    from unittest.mock import patch

    import pytest

    from examples.evaluation_worker import bounded

    docker = tmp_path / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + """
from pathlib import Path
import sys

if sys.argv[1] == 'run':
    Path(__file__).with_name('owned').write_text(sys.argv[sys.argv.index('--name') + 1])
raise SystemExit(1)
""")
    docker.chmod(0o700)
    with patch.dict(os.environ, {'PATH': str(tmp_path) + os.pathsep + os.environ['PATH']}), \
            patch.object(tempfile, 'tempdir', str(tmp_path)), pytest.raises(OSError) as caught:
        bounded(record_evaluator_result, (tmp_path,), 10)
    lease = Path(caught.value.filename)
    assert lease.name == (tmp_path / 'owned').read_text()
    assert lease.is_file()
