"""Long-lived Surya OCR worker. Runs under the *venv-surya* interpreter (Python 3.11),
NOT the Django interpreter. Talks to scanner/surya_client.py via JSON lines.

Protocol (one JSON object per line):
    stdin : {"image": "/abs/path.png"}
    stdout: {"ok": true, "text": "...", "blocks": N}  |  {"ok": false, "error": "..."}
A first line {"ready": true} is emitted once the model backend is up.
"""

import json
import os
import re
import sys
from html import unescape

# Keep the real stdout for the protocol; anything Surya prints goes to stderr.
_proto = os.fdopen(os.dup(1), 'w', buffering=1, encoding='utf-8')
os.dup2(2, 1)
sys.stdout = sys.stderr


def send(obj: dict) -> None:
    _proto.write(json.dumps(obj, ensure_ascii=False) + '\n')
    _proto.flush()


def html_to_text(html: str) -> str:
    html = re.sub(r'<\s*br\s*/?>', '\n', html, flags=re.I)
    html = re.sub(r'</\s*(p|div|li|tr|h[1-6])\s*>', '\n', html, flags=re.I)
    text = unescape(re.sub(r'<[^>]+>', '', html))
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def main() -> None:
    from PIL import Image
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor

    manager = SuryaInferenceManager()
    predictor = RecognitionPredictor(manager)
    manager.start()  # spawn llama-server + load GGUF now, not on first request
    send({'ready': True})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            image = Image.open(req['image']).convert('RGB')
            page = predictor([image], full_page=True)[0]
            blocks = sorted(page.blocks, key=lambda b: b.reading_order)
            parts = [html_to_text(b.html) for b in blocks if not b.skipped and b.html]
            send({
                'ok': True,
                'text': '\n\n'.join(p for p in parts if p),
                'blocks': len(blocks),
            })
        except Exception as exc:  # keep the worker alive across bad inputs
            send({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})

    manager.stop()


if __name__ == '__main__':
    main()
