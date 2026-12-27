"""Create the evaluation dataset skeleton.

* writes ground-truth ``hwNN.txt`` files for the handwritten sentences
  (you add the photos ``hwNN.jpg`` yourself),
* renders printed test images (``prNN.png`` + ``prNN.txt``) from the same
  sentences with several Devanagari fonts and realistic noise,
* writes ``eval/WRITE_THESE.md``: the list of sentences to copy by hand.
"""

import random
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand

FONT_DIRS = ['/usr/share/fonts/truetype']
PREFERRED_FONTS = ['Lohit-Devanagari', 'Samyak-Devanagari', 'Sarai', 'Gargi', 'sahadeva', 'nakula']


def read_sentences(path: Path):
    items = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.startswith('#'):
            sid, _, text = line.partition('\t')
            items.append((sid.strip(), text.strip()))
    return items


def find_fonts():
    found = []
    for base in FONT_DIRS:
        for ttf in Path(base).rglob('*.ttf'):
            if any(name.lower() in ttf.name.lower() for name in PREFERRED_FONTS):
                found.append(ttf)
    return sorted(found)


def render_paragraph(text, font_path, font_px, width, rng):
    """Render wrapped text on a paper-like background, then degrade it a little."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), font_px, layout_engine=ImageFont.Layout.RAQM)
    margin = font_px
    words, lines, cur = text.split(), [], ''
    probe = ImageDraw.Draw(Image.new('L', (10, 10)))
    for w in words:
        trial = f'{cur} {w}'.strip()
        if probe.textlength(trial, font=font) <= width - 2 * margin or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    line_h = int(font_px * 1.7)
    img = Image.new('RGB', (width, 2 * margin + line_h * len(lines)), (250, 250, 246))
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((margin, margin + i * line_h), line, font=font, fill=(25, 25, 25))
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # degradations: tilt, uneven lighting, blur, noise
    angle = rng.uniform(-1.5, 1.5)
    h, w = arr.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    arr = cv2.warpAffine(arr, m, (w, h), borderValue=(250, 250, 246))
    grad = np.linspace(rng.uniform(0.85, 1.0), 1.0, w, dtype=np.float32)[None, :, None]
    arr = np.clip(arr.astype(np.float32) * grad, 0, 255).astype(np.uint8)
    if rng.random() < 0.6:
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.4, 1.1))
    noise = np.random.default_rng(rng.randrange(10**6)).normal(0, rng.uniform(2, 8), arr.shape)
    return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


class Command(BaseCommand):
    help = 'Create the OCR evaluation set skeleton (ground truth, printed images, to-write list).'

    def add_arguments(self, parser):
        parser.add_argument('--dir', default=str(Path(settings.BASE_DIR) / 'eval'))
        parser.add_argument('--seed', type=int, default=7)

    def handle(self, *args, **opts):
        import cv2

        root = Path(opts['dir'])
        sentences = read_sentences(root / 'sentences.txt')
        hw_dir, pr_dir = root / 'handwritten', root / 'printed'
        hw_dir.mkdir(parents=True, exist_ok=True)
        pr_dir.mkdir(parents=True, exist_ok=True)

        # 1. handwritten ground truth
        for sid, text in sentences:
            (hw_dir / f'{sid}.txt').write_text(text + '\n', encoding='utf-8')

        # 2. printed images: paragraphs of 3 consecutive sentences, varied fonts/sizes
        fonts = find_fonts()
        if not fonts:
            self.stderr.write('No Devanagari fonts found; skipping printed samples.')
        else:
            rng = random.Random(opts['seed'])
            texts = [t for _, t in sentences]
            n = 0
            for start in range(0, len(texts) - 2, 3):
                n += 1
                para = ' '.join(texts[start:start + 3])
                font = fonts[(n - 1) % len(fonts)]
                img = render_paragraph(para, font, rng.choice([30, 36, 42]), rng.choice([1000, 1200]), rng)
                name = f'pr{n:02d}'
                cv2.imwrite(str(pr_dir / f'{name}.png'), img)
                (pr_dir / f'{name}.txt').write_text(para + '\n', encoding='utf-8')
            self.stdout.write(f'Rendered {n} printed images using {len(fonts)} fonts.')

        # 3. the to-write list
        lines = [
            '# Sentences to handwrite',
            '',
            'Write each sentence on paper, photograph it, and save the photo as `eval/handwritten/<id>.jpg`.',
            '',
            '- 2-3 lines of writing per photo is fine; keep the page flat and well lit.',
            '- Vary pens, paper (lined / plain) and lighting. A few sloppy ones are good: they show the limits.',
            '- Copy the text exactly (including the danda `।`). If you cannot, edit the matching `.txt` file instead.',
            '',
            '| id | sentence | done |',
            '|---|---|---|',
        ]
        lines += [f'| {sid} | {text} | [ ] |' for sid, text in sentences]
        (root / 'WRITE_THESE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
        self.stdout.write(self.style.SUCCESS(
            f'Done. Handwritten GT: {len(sentences)} files. Sentence list: {root / "WRITE_THESE.md"}'
        ))
