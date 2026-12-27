"""Service layer for Nepali <-> English translation."""


def translate_text(text: str, source_lang: str = 'ne', target_lang: str = 'en') -> str:
    """Translate text using a local/open-source NMT model.

    TODO: Wire up NLLB-200 / MarianMT / IndicTrans2 inference.
    """
    if not text.strip():
        return ''
    return ''
