from __future__ import annotations

from pathlib import Path
import json
import os
import socket
import subprocess
import sys
import time

import psutil


def test_native_fixture_preserves_pid_clock_and_listener_identity(tmp_path: Path) -> None:
    script = tmp_path / 'native'
    script.write_text('#!' + sys.executable + '''
import json,os,socket,time
with socket.socket() as server:
    server.bind(('127.0.0.1',0))
    server.listen()
    print(json.dumps({'pid':os.getpid(),'port':server.getsockname()[1],'clock':time.monotonic()}),flush=True)
    time.sleep(2)
''')
    script.chmod(0o700)
    started = time.monotonic()
    process = subprocess.Popen([str(script)], cwd=tmp_path, env={'HOME': str(tmp_path), 'PATH': os.defpath},
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True, close_fds=True)
    try:
        assert process.stdout is not None
        data = json.loads(process.stdout.readline())
        connections = psutil.Process(process.pid).net_connections(kind='tcp')
        observed = [(item.laddr.ip, item.laddr.port, item.status) for item in connections]
        assert process.pid == data['pid'], (process.pid, data)
        assert started <= data['clock'] <= time.monotonic(), (started, data)
        assert ('127.0.0.1', data['port'], psutil.CONN_LISTEN) in observed, (data, observed)
    finally:
        if process.poll() is None:
            process.terminate()
        process.communicate(timeout=3)
