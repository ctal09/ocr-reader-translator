"""Hybrid document scanning & Nepali OCR service layer.

Routes:
- Printed documents   -> OpenCV (3x upscale, denoise, adaptive threshold) + Tesseract ('nep')
- Handwritten notes   -> OpenCV (border crop) + Surya VLM (separate worker process,
                         CPU / llama.cpp); falls back to EasyOCR ('ne') if Surya is unavailable
- Any document, engine='surya' -> Surya VLM via a separate worker process (CPU / llama.cpp)

Why Surya for handwriting: on a test photo of cursive Nepali handwriting EasyOCR had
~0.70 character error rate vs ~0.23 for Surya (no preprocessing variant closed that gap).
"""

import logging
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytesseract
from django.conf import settings
from django.core.files.base import ContentFile

from .corrector import correct_text, text_quality
from .models import ScannedDocument
from .surya_client import SuryaUnavailable, run_surya

logger = logging.getLogger(__name__)

_EASYOCR_READER = None


def _ensure_lzma_stub() -> None:
    """Guard against pyenv Python 3.8 built without _lzma when importing torchvision."""
    try:
        import _lzma  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType('lzma')
        stub.open = None
        sys.modules.setdefault('lzma', stub)


def _get_easyocr_reader():
    """Lazy-load and cache the EasyOCR Nepali reader."""
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        _ensure_lzma_stub()
        import easyocr

        model_dir = Path(settings.BASE_DIR) / '.easyocr_models'
        model_dir.mkdir(parents=True, exist_ok=True)
        _EASYOCR_READER = easyocr.Reader(
            ['ne'],
            gpu=False,
            verbose=False,
            model_storage_directory=str(model_dir),
        )
    return _EASYOCR_READER


def _crop_black_borders(img: np.ndarray, threshold: int = 25) -> np.ndarray:
    """Remove dark letterboxing borders around a photo if present."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    coords = np.argwhere(gray > threshold)
    if coords.size == 0:
        return img
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return img[y0:y1, x0:x1]


def _order_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as: top-left, top-right, bottom-right, bottom-left."""
    rect = np.zeros((4, 2), dtype='float32')
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def detect_and_warp_document(
    img: np.ndarray, min_area_ratio: float = 0.25
) -> np.ndarray:
    """Detect a 4-corner paper contour via Canny + Douglas-Peucker and warp flat.

    Falls back to border-cropped original if no clear page contour is found
    (e.g., tight screenshots).
    """
    cropped = _crop_black_borders(img)
    h, w = cropped.shape[:2]
    if h < 40 or w < 40:
        return cropped

    target_h = 800.0
    ratio = h / target_h
    resized = cv2.resize(cropped, (max(1, int(w / ratio)), int(target_h)))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    min_area = resized.shape[0] * resized.shape[1] * min_area_ratio
    page_quad = None
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            break
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4:
            page_quad = approx.reshape(4, 2).astype('float32') * ratio
            break

    if page_quad is None:
        return cropped

    rect = _order_points(page_quad)
    tl, tr, br, bl = rect
    max_w = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    max_h = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    if max_w < 40 or max_h < 40:
        return cropped

    dst = np.array(
        [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
        dtype='float32',
    )
    matrix = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(cropped, matrix, (max_w, max_h))


def preprocess_printed(image_path: str) -> np.ndarray:
    """Warp page (if applicable), upscale, denoise, and binarize printed text."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Unable to read image at {image_path}')
    warped = detect_and_warp_document(img)
    upscaled = cv2.resize(warped, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    return cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )


def preprocess_handwritten(image_path: str) -> np.ndarray:
    """Prepare a handwritten note image by cropping borders and warping page."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f'Unable to read image at {image_path}')
    return detect_and_warp_document(img)


def extract_with_tesseract(processed_img: np.ndarray) -> dict:
    """Run Tesseract ('nep') OCR and compute normalized confidence (0.0-1.0)."""
    config = '--oem 3 --psm 6'
    text = pytesseract.image_to_string(processed_img, lang='nep', config=config).strip()
    data = pytesseract.image_to_data(
        processed_img,
        lang='nep',
        config=config,
        output_type=pytesseract.Output.DICT,
    )
    confs = [
        float(c) / 100.0
        for c, word in zip(data.get('conf', []), data.get('text', []))
        if str(word).strip() and float(c) >= 0
    ]
    avg_conf: Optional[float] = round(sum(confs) / len(confs), 3) if confs else None
    return {'text': text, 'confidence': avg_conf}


def extract_with_easyocr(processed_img: np.ndarray) -> dict:
    """Run EasyOCR ('ne') on a preprocessed handwritten image."""
    reader = _get_easyocr_reader()
    results = reader.readtext(processed_img, detail=1, paragraph=False)
    lines = [item[1] for item in results if item[1].strip()]
    confs = [float(item[2]) for item in results]
    avg_conf: Optional[float] = round(sum(confs) / len(confs), 3) if confs else None
    return {'text': '\n'.join(lines).strip(), 'confidence': avg_conf}


def extract_with_surya(img: np.ndarray, max_side: int = 1600) -> dict:
    """Run Surya on a BGR image. Surya wants natural (non-binarized) images.

    The image is downscaled (CPU speed) and handed to the worker via a temp file.
    Surya reports no per-word confidence, so confidence is None.
    """
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / 'surya_input.png')
        cv2.imwrite(path, img)
        text = run_surya(path)
    return {'text': text.strip(), 'confidence': None}


def _save_processed_image(document: ScannedDocument, img: np.ndarray) -> None:
    """Encode an OpenCV image as PNG and save to document.processed_image."""
    ok, buffer = cv2.imencode('.png', img)
    if not ok:
        return
    if document.processed_image:  # rescan: don't leave the previous file orphaned
        document.processed_image.delete(save=False)
    filename = f'processed_{document.pk}.png'
    document.processed_image.save(filename, ContentFile(buffer.tobytes()), save=False)


def tidy_lines(text: str, keep_paragraphs: bool) -> str:
    """Strip the HTML-source indentation Surya leaves on lines and tidy blank lines.

    Handwriting comes back as one block per line, so blank lines between them are
    noise; for printed pages one blank line between blocks is kept as a paragraph break.
    """
    lines = [ln.strip() for ln in text.splitlines()]
    if not keep_paragraphs:
        return '\n'.join(ln for ln in lines if ln)
    out = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return '\n'.join(out).strip()


def _run_engine(engine: str, image_path: str):
    """Preprocess for ``engine`` and run it. Returns (processed_image, result)."""
    if engine == 'tesseract':
        processed = preprocess_printed(image_path)
        return processed, extract_with_tesseract(processed)
    if engine == 'easyocr':
        processed = preprocess_handwritten(image_path)
        return processed, extract_with_easyocr(processed)
    if engine == 'surya':
        processed = preprocess_handwritten(image_path)  # border crop only
        return processed, extract_with_surya(processed)
    raise ValueError(f'Unknown OCR engine: {engine}')


def process_document(document: ScannedDocument, engine: str = 'auto') -> ScannedDocument:
    """Run OCR for a ScannedDocument with the chosen engine and persist results.

    engine: 'auto' (printed -> tesseract, handwritten -> surya), 'tesseract',
    'easyocr' or 'surya'.
    """
    image_path = document.original_image.path
    handwritten = document.doc_type == ScannedDocument.DocType.HANDWRITTEN
    if engine == 'auto':
        engine = 'surya' if handwritten else 'tesseract'

    started = time.perf_counter()
    try:
        try:
            processed, result = _run_engine(engine, image_path)
        except SuryaUnavailable:
            if engine != 'surya' or not handwritten:
                raise
            logger.warning('Surya unavailable; falling back to EasyOCR for #%s', document.pk)
            engine = 'easyocr'
            processed, result = _run_engine(engine, image_path)

        _save_processed_image(document, processed)
        raw_text = result['text']
        if engine == 'surya':
            raw_text = tidy_lines(raw_text, keep_paragraphs=not handwritten)
        correction = correct_text(raw_text, dedupe_repeats=handwritten)
        document.raw_text = raw_text
        document.text_quality = text_quality(raw_text)  # raw: the corrector inflates it
        document.extracted_text = correction['corrected_text']
        document.confidence_score = result['confidence']
        document.engine_used = engine
        document.status = ScannedDocument.Status.PROCESSED
    except Exception:
        logger.exception('OCR (%s) failed for ScannedDocument #%s', engine, document.pk)
        document.engine_used = engine
        document.status = ScannedDocument.Status.FAILED
    document.processing_seconds = round(time.perf_counter() - started, 2)

    document.save()
    return document
