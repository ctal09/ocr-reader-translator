"""OCR accuracy metrics: character / word error rate on normalised Nepali text."""

import re
import unicodedata
from typing import List, Sequence, Tuple

_ZERO_WIDTH = re.compile('[\u200b\u200c\u200d\ufeff]')


def normalize(text: str) -> str:
    """NFC, drop zero-width characters, collapse all whitespace to single spaces."""
    text = unicodedata.normalize('NFC', text or '')
    text = _ZERO_WIDTH.sub('', text)
    return re.sub(r'\s+', ' ', text).strip()


def edit_distance(a: Sequence, b: Sequence) -> int:
    """Unit-cost Levenshtein distance between two sequences (DP, O(len(a)*len(b)))."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_errors(hyp: str, ref: str) -> Tuple[int, int]:
    """(edit operations, reference length) at character level."""
    h, r = normalize(hyp), normalize(ref)
    return edit_distance(h, r), len(r)


def word_errors(hyp: str, ref: str) -> Tuple[int, int]:
    """(edit operations, reference length) at word level."""
    h, r = normalize(hyp).split(), normalize(ref).split()
    return edit_distance(h, r), len(r)


def cer(hyp: str, ref: str) -> float:
    errs, n = char_errors(hyp, ref)
    return errs / n if n else 0.0


def wer(hyp: str, ref: str) -> float:
    errs, n = word_errors(hyp, ref)
    return errs / n if n else 0.0


def corpus_rate(pairs: List[Tuple[int, int]]) -> float:
    """Pooled error rate: total errors / total reference length.

    Better than averaging per-image rates, which lets one short image dominate.
    """
    total = sum(n for _, n in pairs)
    return sum(e for e, _ in pairs) / total if total else 0.0
