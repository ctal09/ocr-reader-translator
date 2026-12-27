"""Django-side client for the Surya worker (runs in a separate Python 3.11 venv)."""

import atexit
import json
import os
import subprocess
import threading
from pathlib import Path

from django.conf import settings

_WORKER_SCRIPT = Path(__file__).resolve().parent / 'surya_worker.py'
_lock = threading.Lock()
_proc = None


class SuryaUnavailable(RuntimeError):
    """Surya venv / llama-server missing or worker failed to start."""


def _stop_worker() -> None:
    global _proc
    if _proc and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _proc.kill()
    _proc = None


def _start_worker() -> subprocess.Popen:
    python = Path(settings.SURYA_PYTHON)
    if not python.is_file():
        raise SuryaUnavailable(
            f'Surya interpreter not found at {python}. See requirements.txt.'
        )
    env = os.environ.copy()
    llama = getattr(settings, 'LLAMA_CPP_BINARY', '')
    if llama:
        env['LLAMA_CPP_BINARY'] = str(llama)
    proc = subprocess.Popen(
        [str(python), str(_WORKER_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,  # inherit: Surya/llama-server logs show in the runserver console
        text=True,
        encoding='utf-8',
        env=env,
    )
    ready = proc.stdout.readline()  # blocks while the model loads (first call only)
    if not ready or not json.loads(ready).get('ready'):
        proc.kill()
        raise SuryaUnavailable(
            'Surya worker failed to start. Check the console log '
            '(is llama-server installed? see requirements.txt).'
        )
    atexit.register(_stop_worker)
    return proc


def run_surya(image_path: str) -> str:
    """OCR one image with Surya and return the extracted text."""
    global _proc
    with _lock:  # one CPU job at a time
        if _proc is None or _proc.poll() is not None:
            _proc = _start_worker()
        _proc.stdin.write(json.dumps({'image': image_path}) + '\n')
        _proc.stdin.flush()
        line = _proc.stdout.readline()
        if not line:
            _stop_worker()
            raise SuryaUnavailable('Surya worker exited unexpectedly.')
        reply = json.loads(line)
    if not reply.get('ok'):
        raise RuntimeError(reply.get('error', 'Unknown Surya error'))
    return reply['text']
