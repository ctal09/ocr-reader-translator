"""Nepali OCR post-processing using Weighted Devanagari Edit Distance & Bigrams.

Two-stage correction:
1. Non-word correction: Dynamic-programming Levenshtein distance with reduced
   costs for visually similar Devanagari characters and matras, ranked by
   vocabulary weight and neighbor bigram context.
2. Real-word confusion resolution: Replaces a valid dictionary word only when
   a close visual neighbor (edit cost <= 0.75) has a strictly stronger bigram
   match with adjacent words (e.g., 'हावा, पाती' -> 'हावा, पानी').
"""

import pickle
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DATA_DIR = Path(__file__).resolve().parent / 'data'
VOCAB_PATH = DATA_DIR / 'nepali_vocab.txt'
BIGRAM_PATH = DATA_DIR / 'nepali_bigrams.txt'
WORDLIST_PATH = DATA_DIR / 'nepali_wordlist.txt'   # large dictionary (no frequencies)
BKTREE_CACHE = DATA_DIR / '_bktree.pkl'
DEFAULT_FREQ = 20.0   # weight for dictionary words that have no entry in nepali_vocab.txt

_DEVANAGARI_RE = re.compile(r'[\u0900-\u097F]')
_PUNCT_CHARS = set('।॥.,;:!?()-[]{}\'"‘’“”/\\|')

_MATRAS_AND_SIGNS = set('ािीुूेैोौ्ंँःृ')

_CONFUSION_PAIRS = [
    ('स', 'म'),
    ('प', 'भ'),
    ('प', 'म'),
    ('म', 'भ'),
    ('त', 'न'),
    ('ब', 'व'),
    ('ष', 'ब'),
    ('ख', 'र'),
    ('घ', 'ध'),
    ('य', 'थ'),
    ('थ', 'भ'),
    ('च', 'ज'),
    ('ट', 'ठ'),
    ('ड', 'ढ'),
    ('द', 'ह'),
    ('द', 'ध'),
    ('अ', 'उ'),
    ('अ', 'ज'),
    ('न', 'ल'),
    ('ण', 'न'),
    ('श', 'स'),
    ('ष', 'स'),
    ('क', 'फ'),
    ('र', 'व'),
    ('ग', 'म'),
    ('व', 'च'),
    ('थ', 'झ'),
    ('म', 'ब'),
    ('र', 'य'),
    ('ह', 'व'),
    ('क', 'ष'),
    ('ज', 'झ'),
    ('भ', 'ध'),
    ('त', 'भ'),
    ('ा', 'ो'),
    ('ि', 'ी'),
    ('ु', 'ू'),
    ('े', 'ै'),
    ('ो', 'ौ'),
    ('ं', 'ँ'),
]

# --- Tunables (see scanner/eval notes): conservative by default because the
# vocabulary is small, so "not in dictionary" is weak evidence of an OCR error.
NONWORD_COST_PER_CHAR = 0.34   # max edit cost allowed = len(word) * this ...
NONWORD_MAX_COST = 2.0         # ... capped here
ANCHORED_MAX_COST = 2.5        # looser cap for words suggested by a known bigram neighbour
NONWORD_MIN_LEN = 4            # never "fix" very short out-of-vocab tokens
REALWORD_MAX_COST = 0.35       # swap a valid word only for a 1-confusable-char neighbour
MIN_MARGIN = 0.0               # best candidate must beat runner-up by this score gap

SIMILAR_CHAR_COST: Dict[Tuple[str, str], float] = {}
for _a, _b in _CONFUSION_PAIRS:
    SIMILAR_CHAR_COST[(_a, _b)] = 0.35
    SIMILAR_CHAR_COST[(_b, _a)] = 0.35


@lru_cache(maxsize=1)
def load_vocab() -> Dict[str, float]:
    """Load Nepali word -> frequency weight mapping."""
    vocab: Dict[str, float] = {}
    if not VOCAB_PATH.exists():
        return vocab
    with VOCAB_PATH.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            word = parts[0].strip()
            weight = float(parts[1]) if len(parts) > 1 else 50.0
            if word:
                vocab[word] = max(vocab.get(word, 0.0), weight)
    return vocab


@lru_cache(maxsize=1)
def load_bigrams() -> Dict[Tuple[str, str], float]:
    """Load Nepali (prev_word, next_word) -> weight mapping."""
    bigrams: Dict[Tuple[str, str], float] = {}
    if not BIGRAM_PATH.exists():
        return bigrams
    with BIGRAM_PATH.open('r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) >= 2:
                w1, w2 = parts[0].strip(), parts[1].strip()
                weight = float(parts[2]) if len(parts) > 2 else 80.0
                bigrams[(w1, w2)] = weight
    return bigrams


# ---------------------------------------------------------------------------
# Large dictionary + BK-tree (metric-tree search over Levenshtein distance)
# ---------------------------------------------------------------------------

def levenshtein(a: str, b: str, bound: int = 99) -> int:
    """Plain Levenshtein distance (unit costs) with early exit above ``bound``.

    The BK-tree needs a true metric (triangle inequality), which the weighted
    distance below is not, so the tree is built on this one and the weighted
    distance is only used to re-rank the few candidates the tree returns.
    """
    if a == b:
        return 0
    if abs(len(a) - len(b)) > bound:
        return bound + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        row_min = i
        for j, cb in enumerate(b, 1):
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            cur.append(v)
            if v < row_min:
                row_min = v
        if row_min > bound:
            return bound + 1
        prev = cur
    return prev[-1]


class BKTree:
    """Burkhard-Keller tree. Stored flat (parallel lists) so it pickles cheaply."""

    def __init__(self) -> None:
        self.words: List[str] = []
        self.children: List[Dict[int, int]] = []

    def add(self, word: str) -> None:
        if not self.words:
            self.words.append(word)
            self.children.append({})
            return
        node = 0
        while True:
            d = levenshtein(word, self.words[node])
            if d == 0:
                return
            nxt = self.children[node].get(d)
            if nxt is None:
                self.words.append(word)
                self.children.append({})
                self.children[node][d] = len(self.words) - 1
                return
            node = nxt

    def search(self, word: str, tolerance: int) -> List[Tuple[str, int]]:
        """All stored words within ``tolerance`` edits of ``word``."""
        if not self.words:
            return []
        out: List[Tuple[str, int]] = []
        stack = [0]
        while stack:
            node = stack.pop()
            d = levenshtein(word, self.words[node])
            if d <= tolerance:
                out.append((self.words[node], d))
            for edge, child in self.children[node].items():
                if d - tolerance <= edge <= d + tolerance:
                    stack.append(child)
        return out


def _read_wordlist() -> List[str]:
    words: List[str] = []
    if WORDLIST_PATH.exists():
        with WORDLIST_PATH.open('r', encoding='utf-8') as f:
            for line in f:
                w = unicodedata.normalize('NFC', line.strip())
                if w and not w.startswith('#'):
                    words.append(w)
    return words


@lru_cache(maxsize=1)
def known_words() -> frozenset:
    """Every word we consider a valid Nepali word (big dictionary + curated vocab)."""
    return frozenset(_read_wordlist()) | frozenset(load_vocab())


@lru_cache(maxsize=1)
def load_bktree() -> BKTree:
    """Load the BK-tree from its pickle cache, rebuilding it if stale or missing."""
    sources = [p for p in (WORDLIST_PATH, VOCAB_PATH) if p.exists()]
    stamp = [(p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sources]
    if BKTREE_CACHE.exists():
        try:
            with BKTREE_CACHE.open('rb') as f:
                saved_stamp, tree = pickle.load(f)
            if saved_stamp == stamp:
                return tree
        except Exception:
            pass
    tree = BKTree()
    for w in sorted(known_words(), key=lambda x: (len(x), x)):
        if len(w) >= 3:  # 1-2 letter "words" are mostly dictionary fragments
            tree.add(w)
    try:
        with BKTREE_CACHE.open('wb') as f:
            pickle.dump((stamp, tree), f, protocol=pickle.HIGHEST_PROTOCOL)
    except OSError:
        pass
    return tree


def _char_indel_cost(ch: str) -> float:
    return 0.65 if ch in _MATRAS_AND_SIGNS else 1.0


def _char_sub_cost(a: str, b: str) -> float:
    if a == b:
        return 0.0
    return SIMILAR_CHAR_COST.get((a, b), 1.0)


def weighted_edit_distance(source: str, target: str) -> float:
    """Compute Weighted Devanagari Levenshtein distance via Dynamic Programming."""
    m, n = len(source), len(target)
    if m == 0:
        return sum(_char_indel_cost(c) for c in target)
    if n == 0:
        return sum(_char_indel_cost(c) for c in source)

    prev = [0.0] * (n + 1)
    for j in range(1, n + 1):
        prev[j] = prev[j - 1] + _char_indel_cost(target[j - 1])

    for i in range(1, m + 1):
        curr = [prev[0] + _char_indel_cost(source[i - 1])] + [0.0] * n
        s_ch = source[i - 1]
        for j in range(1, n + 1):
            t_ch = target[j - 1]
            del_cost = prev[j] + _char_indel_cost(s_ch)
            ins_cost = curr[j - 1] + _char_indel_cost(t_ch)
            sub_cost = prev[j - 1] + _char_sub_cost(s_ch, t_ch)
            curr[j] = min(del_cost, ins_cost, sub_cost)
        prev = curr

    return round(prev[n], 4)


def _split_punct(token: str) -> Tuple[str, str, str]:
    """Split a token into (leading_punct, core_word, trailing_punct)."""
    start = 0
    end = len(token)
    while start < end and (token[start] in _PUNCT_CHARS or not _DEVANAGARI_RE.match(token[start])):
        start += 1
    while end > start and (token[end - 1] in _PUNCT_CHARS or not _DEVANAGARI_RE.match(token[end - 1])):
        end -= 1
    return token[:start], token[start:end], token[end:]


def _bigram_bonus(
    prev_word: Optional[str],
    candidate: str,
    next_word: Optional[str],
    bigrams: Dict[Tuple[str, str], float],
) -> float:
    bonus = 0.0
    if prev_word and (prev_word, candidate) in bigrams:
        bonus += bigrams[(prev_word, candidate)]
    if next_word and (candidate, next_word) in bigrams:
        bonus += bigrams[(candidate, next_word)]
    return bonus


def _best_candidate(
    word: str,
    prev_word: Optional[str],
    next_word: Optional[str],
    vocab: Dict[str, float],
    bigrams: Dict[Tuple[str, str], float],
    max_dist: float,
) -> Optional[str]:
    """Pick the best dictionary word for ``word``.

    1. The BK-tree returns every dictionary word within <= 2 plain edits.
    2. Those few candidates are re-ranked with the weighted Devanagari edit
       distance, word frequency and bigram context.
    """
    tolerance = 1 if max_dist <= REALWORD_MAX_COST else 2
    best_word = None
    best_score = float('-inf')
    second_score = float('-inf')

    candidates = {c for c, _ in load_bktree().search(word, tolerance)}
    # Context-driven candidates: words that form a known bigram with a neighbour.
    # They are tested against a looser cost cap because the context backs them up.
    anchored = set()
    if len(word) >= NONWORD_MIN_LEN and max_dist > REALWORD_MAX_COST:
        for (w1, w2) in bigrams:
            if (prev_word and w1 == prev_word) or (next_word and w2 == next_word):
                anchored.add(w2 if w1 == prev_word else w1)
        candidates |= anchored

    for cand in sorted(candidates):  # sorted: ties must break the same way every run
        dist = weighted_edit_distance(word, cand)
        limit = max(max_dist, ANCHORED_MAX_COST) if cand in anchored else max_dist
        if dist > limit:
            continue
        freq = vocab.get(cand, DEFAULT_FREQ)
        b_bonus = _bigram_bonus(prev_word, cand, next_word, bigrams)
        score = -dist * 12.0 + (freq * 0.05) + (b_bonus * 0.30)
        if score > best_score:
            second_score = best_score
            best_score = score
            best_word = cand
        elif score > second_score:
            second_score = score

    if best_word is not None and best_score - second_score < MIN_MARGIN:
        return None  # ambiguous: leave the OCR output alone
    return best_word


def text_quality(text: str) -> Optional[float]:
    """Share (0-1) of Devanagari words that are valid Nepali dictionary words.

    A confidence proxy for engines that report none (Surya). Measured on a
    handwriting photo: correct text scored 0.96, garbled OCR about 0.5.
    Returns None when the text has too few words to judge.
    """
    known = known_words()
    words = [
        w for w in (_split_punct(t)[1] for t in text.split())
        if len(w) >= 2 and _DEVANAGARI_RE.search(w)
    ]
    if len(words) < 3:
        return None
    return round(sum(w in known for w in words) / len(words), 3)


def collapse_repeated_words(text: str) -> str:
    """Drop immediate word repeats ('माथि माथि' -> 'माथि').

    Handwriting recognizers often read a struck-out word and the word written
    after it as the same token twice.
    """
    return re.sub(r'(?<![\u0900-\u097F])([\u0900-\u097F]{2,})(?:[ \t]+\1)+(?![\u0900-\u097F])', r'\1', text)


def correct_text(text: str, dedupe_repeats: bool = False) -> dict:
    """Correct Nepali OCR text using Weighted Edit Distance & Bigram context.

    Returns:
        {
            'corrected_text': str,
            'changes': list of {'original': str, 'corrected': str},
        }
    """
    if not text or not text.strip():
        return {'corrected_text': text, 'changes': []}
    if dedupe_repeats:
        text = collapse_repeated_words(text)

    vocab = load_vocab()
    known = known_words()
    bigrams = load_bigrams()
    changes: List[Dict[str, str]] = []
    corrected_lines: List[str] = []

    for line in text.splitlines():
        raw_tokens = line.split(' ')
        parsed = [_split_punct(tok) if tok else ('', '', '') for tok in raw_tokens]
        cores = [p[1] for p in parsed]

        new_tokens: List[str] = []
        for idx, (lead, core, trail) in enumerate(parsed):
            if not core or not _DEVANAGARI_RE.search(core) or len(core) < 2:
                new_tokens.append(raw_tokens[idx])
                continue

            prev_core = cores[idx - 1] if idx > 0 and cores[idx - 1] else None
            next_core = cores[idx + 1] if idx + 1 < len(cores) and cores[idx + 1] else None

            replacement = core
            if core not in known:
                if len(core) >= NONWORD_MIN_LEN:
                    max_dist = min(NONWORD_MAX_COST, max(1.0, len(core) * NONWORD_COST_PER_CHAR))
                    cand = _best_candidate(core, prev_core, next_core, vocab, bigrams, max_dist)
                    if cand and cand != core:
                        replacement = cand
            else:
                # Real-word confusion check: only override if a very close visual
                # neighbor has a strictly stronger bigram match with neighbors.
                current_bigram = _bigram_bonus(prev_core, core, next_core, bigrams)
                cand = _best_candidate(core, prev_core, next_core, vocab, bigrams, max_dist=REALWORD_MAX_COST)
                if cand and cand != core:
                    cand_bigram = _bigram_bonus(prev_core, cand, next_core, bigrams)
                    if cand_bigram > current_bigram:
                        replacement = cand

            if replacement != core:
                changes.append({'original': core, 'corrected': replacement})
                cores[idx] = replacement

            new_tokens.append(f'{lead}{replacement}{trail}')

        corrected_lines.append(' '.join(new_tokens))

    return {
        'corrected_text': '\n'.join(corrected_lines),
        'changes': changes,
    }
