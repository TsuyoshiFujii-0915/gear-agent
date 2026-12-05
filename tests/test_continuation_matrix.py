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
