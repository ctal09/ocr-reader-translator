"""Evaluate OCR engines (and the corrector) on the labelled evaluation set.

Layout: eval/<set>/<name>.jpg|png|jpeg  +  eval/<set>/<name>.txt  (typed ground truth)

Raw OCR output is cached (eval/.ocr_cache.json), so after changing the corrector you
can re-run in seconds without re-running slow engines like Surya.
"""

import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from scanner.corrector import correct_text, text_quality
from scanner.metrics import char_errors, corpus_rate, word_errors
from scanner.models import ScannedDocument
from scanner.services import _run_engine

IMAGE_EXTS = {'.jpg', '.jpeg', '.png'}
DEFAULT_ENGINES = {'handwritten': 'surya,easyocr', 'printed': 'tesseract,surya'}


def collect_samples(set_dir: Path, split: str):
    """Images that have a matching .txt, in a stable order, filtered by split."""
    items = sorted(
        p for p in set_dir.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and p.with_suffix('.txt').exists()
    )
    if split == 'test':      # every 3rd image is held out for the final numbers
        return [p for i, p in enumerate(items) if i % 3 == 2]
    if split == 'tune':
        return [p for i, p in enumerate(items) if i % 3 != 2]
    return items


class Command(BaseCommand):
    help = 'Compute CER/WER for each OCR engine, with and without the corrector.'

    def add_arguments(self, parser):
        parser.add_argument('--dir', default=str(Path(settings.BASE_DIR) / 'eval'))
        parser.add_argument('--set', choices=['handwritten', 'printed', 'all'], default='all')
        parser.add_argument('--engines', help='comma list; default depends on the set')
        parser.add_argument('--split', choices=['tune', 'test', 'all'], default='all',
                            help='tune = 2/3 of images (for tuning), test = held-out 1/3')
        parser.add_argument('--limit', type=int, default=0, help='max images per set (0 = all)')
        parser.add_argument('--no-cache', action='store_true', help='ignore cached OCR output')

    def handle(self, *args, **opts):
        root = Path(opts['dir'])
        cache_path = root / '.ocr_cache.json'
        cache = {}
        if cache_path.exists() and not opts['no_cache']:
            cache = json.loads(cache_path.read_text(encoding='utf-8'))

        sets = ['handwritten', 'printed'] if opts['set'] == 'all' else [opts['set']]
        rows = []
        for set_name in sets:
            set_dir = root / set_name
            if not set_dir.is_dir():
                self.stderr.write(f'Skipping {set_name}: {set_dir} not found')
                continue
            samples = collect_samples(set_dir, opts['split'])
            if opts['limit']:
                samples = samples[:opts['limit']]
            if not samples:
                self.stderr.write(f'No labelled images in {set_dir} (need image + .txt)')
                continue
            engines = (opts['engines'] or DEFAULT_ENGINES[set_name]).split(',')
            for engine in engines:
                for img in samples:
                    rows.append(self._evaluate_one(set_name, engine, img, cache, cache_path))
        if not rows:
            raise CommandError('Nothing evaluated. Add photos next to the ground-truth .txt files.')
        self._report(rows, root)

    def _evaluate_one(self, set_name, engine, img: Path, cache, cache_path: Path):
        key = f'{engine}|{img.parent.name}/{img.name}|{img.stat().st_mtime_ns}'
        ref = img.with_suffix('.txt').read_text(encoding='utf-8')
        handwritten = set_name == 'handwritten'
        row = {'set': set_name, 'engine': engine, 'image': img.name, 'error': ''}
        if key not in cache:
            started = time.perf_counter()
            try:
                _, result = _run_engine(engine, str(img))
                text = result['text']
                if engine == 'surya':
                    from scanner.services import tidy_lines
                    text = tidy_lines(text, keep_paragraphs=not handwritten)
                cache[key] = {'text': text, 'seconds': round(time.perf_counter() - started, 2)}
            except Exception as exc:  # keep going: one bad image must not stop the run
                row['error'] = f'{type(exc).__name__}: {exc}'
                self.stderr.write(f'{engine} failed on {img.name}: {row["error"]}')
                return row
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
            self.stdout.write(f'  ran {engine:9s} {img.name} ({cache[key]["seconds"]}s)')
        raw = cache[key]['text']
        corrected = correct_text(raw, dedupe_repeats=handwritten)['corrected_text']
        row.update({
            'seconds': cache[key]['seconds'],
            'quality': text_quality(raw),
            'raw_c': char_errors(raw, ref), 'cor_c': char_errors(corrected, ref),
            'raw_w': word_errors(raw, ref), 'cor_w': word_errors(corrected, ref),
        })
        return row

    def _report(self, rows, root: Path):
        ok = [r for r in rows if not r['error']]
        groups = defaultdict(list)
        for r in ok:
            groups[(r['set'], r['engine'])].append(r)

        header = f'{"set":12s}{"engine":10s}{"n":>4s}  {"CER raw":>8s}{"CER corr":>9s}  {"WER raw":>8s}{"WER corr":>9s}  {"quality":>8s}{"sec/img":>8s}'
        self.stdout.write('\n' + header)
        self.stdout.write('-' * len(header))
        for (set_name, engine), rs in sorted(groups.items()):
            qs = [r['quality'] for r in rs if r['quality'] is not None]
            self.stdout.write(
                f'{set_name:12s}{engine:10s}{len(rs):4d}  '
                f'{corpus_rate([r["raw_c"] for r in rs]):8.3f}{corpus_rate([r["cor_c"] for r in rs]):9.3f}  '
                f'{corpus_rate([r["raw_w"] for r in rs]):8.3f}{corpus_rate([r["cor_w"] for r in rs]):9.3f}  '
                f'{(sum(qs) / len(qs) if qs else float("nan")):8.2f}'
                f'{sum(r["seconds"] for r in rs) / len(rs):8.1f}'
            )
        failed = len(rows) - len(ok)
        if failed:
            self.stdout.write(self.style.WARNING(f'{failed} image(s) failed; see errors above.'))

        out_dir = root / 'results'
        out_dir.mkdir(exist_ok=True)
        out = out_dir / f'{datetime.now():%Y%m%d_%H%M%S}.csv'
        with out.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['set', 'engine', 'image', 'cer_raw', 'cer_corrected', 'wer_raw', 'wer_corrected', 'quality', 'seconds', 'error'])
            for r in rows:
                if r['error']:
                    w.writerow([r['set'], r['engine'], r['image']] + [''] * 6 + [r['error']])
                    continue
                rate = lambda t: round(t[0] / t[1], 4) if t[1] else ''
                w.writerow([r['set'], r['engine'], r['image'], rate(r['raw_c']), rate(r['cor_c']),
                            rate(r['raw_w']), rate(r['cor_w']), r['quality'], r['seconds'], ''])
        self.stdout.write(f'\nPer-image results: {out}')
