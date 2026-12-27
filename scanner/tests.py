import shutil
import tempfile
from io import BytesIO
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .models import ScannedDocument


def _make_test_image_bytes() -> bytes:
    buf = BytesIO()
    img = Image.new('RGB', (120, 60), color='white')
    img.save(buf, format='PNG')
    return buf.getvalue()


class HybridScannerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._media_dir = tempfile.mkdtemp(prefix='ocr_test_media_')
        cls._override = override_settings(MEDIA_ROOT=cls._media_dir)
        cls._override.enable()

    @classmethod
    def tearDownClass(cls):
        cls._override.disable()
        shutil.rmtree(cls._media_dir, ignore_errors=True)
        super().tearDownClass()

    def test_upload_page_renders(self):
        response = self.client.get(reverse('scanner:upload'))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Upload Document for Nepali OCR')

    @patch('scanner.services.extract_with_tesseract')
    def test_printed_upload_routes_to_tesseract(self, mock_tesseract):
        mock_tesseract.return_value = {'text': 'नेपाली पाठ', 'confidence': 0.92}
        upload = SimpleUploadedFile('printed.png', _make_test_image_bytes(), content_type='image/png')

        response = self.client.post(
            reverse('scanner:upload'),
            {
                'title': 'Printed Notice',
                'doc_type': ScannedDocument.DocType.PRINTED,
                'engine': 'auto',
                'original_image': upload,
            },
        )
        doc = ScannedDocument.objects.get()
        self.assertRedirects(response, reverse('scanner:detail', args=[doc.pk]))
        self.assertEqual(doc.engine_used, 'tesseract')
        self.assertEqual(doc.status, ScannedDocument.Status.PROCESSED)
        self.assertEqual(doc.extracted_text, 'नेपाली पाठ')
        self.assertAlmostEqual(doc.confidence_score, 0.92)
        mock_tesseract.assert_called_once()

    def _post_handwritten(self):
        upload = SimpleUploadedFile('notes.png', _make_test_image_bytes(), content_type='image/png')
        self.client.post(
            reverse('scanner:upload'),
            {
                'title': 'Notebook Page',
                'doc_type': ScannedDocument.DocType.HANDWRITTEN,
                'engine': 'auto',
                'original_image': upload,
            },
        )
        return ScannedDocument.objects.get()

    @patch('scanner.services.extract_with_surya')
    def test_handwritten_upload_routes_to_surya(self, mock_surya):
        mock_surya.return_value = {'text': 'हस्तलिखित नोट', 'confidence': None}
        doc = self._post_handwritten()
        self.assertEqual(doc.engine_used, 'surya')
        self.assertEqual(doc.status, ScannedDocument.Status.PROCESSED)
        self.assertEqual(doc.extracted_text, 'हस्तलिखित नोट')
        mock_surya.assert_called_once()

    @patch('scanner.services.extract_with_easyocr')
    @patch('scanner.services.extract_with_surya')
    def test_handwritten_falls_back_to_easyocr_if_surya_missing(self, mock_surya, mock_easyocr):
        from .surya_client import SuryaUnavailable

        mock_surya.side_effect = SuryaUnavailable('no interpreter')
        mock_easyocr.return_value = {'text': 'हस्तलिखित नोट', 'confidence': 0.5}
        doc = self._post_handwritten()
        self.assertEqual(doc.engine_used, 'easyocr')
        self.assertEqual(doc.status, ScannedDocument.Status.PROCESSED)

    @patch('scanner.services.extract_with_surya')
    def test_handwritten_repeated_word_from_strikethrough_is_collapsed(self, mock_surya):
        mock_surya.return_value = {'text': 'कर्मचारी माथि माथि निगरानी', 'confidence': None}
        doc = self._post_handwritten()
        self.assertEqual(doc.raw_text, 'कर्मचारी माथि माथि निगरानी')
        self.assertEqual(doc.extracted_text, 'कर्मचारी माथि निगरानी')

    def test_detail_save_edited_text_and_api_list(self):
        upload = SimpleUploadedFile('sample.png', _make_test_image_bytes(), content_type='image/png')
        doc = ScannedDocument.objects.create(
            title='Editable Scan',
            doc_type=ScannedDocument.DocType.PRINTED,
            original_image=upload,
            extracted_text='पुरानो पाठ',
            status=ScannedDocument.Status.PROCESSED,
            engine_used='tesseract',
        )

        post_resp = self.client.post(
            reverse('scanner:detail', args=[doc.pk]),
            {'extracted_text': 'नयाँ पाठ'},
        )
        self.assertRedirects(post_resp, reverse('scanner:detail', args=[doc.pk]))
        doc.refresh_from_db()
        self.assertEqual(doc.extracted_text, 'नयाँ पाठ')

        api_resp = self.client.get(reverse('scanner:list'))
        self.assertEqual(api_resp.status_code, 200)
        self.assertEqual(len(api_resp.json()['scans']), 1)


class NepaliCorrectorTests(TestCase):
    def test_weighted_edit_distance_prefers_similar_devanagari_chars(self):
        from .corrector import weighted_edit_distance

        # 'स' and 'म' are a visual confusion pair (cost 0.35 < 1.0)
        self.assertLess(
            weighted_edit_distance('साटो', 'माटो'),
            weighted_edit_distance('साटो', 'काटो'),
        )

    def test_corrects_non_words_and_preserves_punctuation(self):
        from .corrector import correct_text

        raw = 'वायुसण्डन र चेलेको पनिनह।'
        result = correct_text(raw)
        self.assertIn('वायुमण्डल', result['corrected_text'])
        self.assertIn('चलेको', result['corrected_text'])
        self.assertTrue(result['corrected_text'].endswith('।'))

    def test_bigram_resolves_real_word_confusions(self):
        from .corrector import correct_text

        raw = 'हावा पाती ढुङ्गा साटो'
        result = correct_text(raw)
        self.assertEqual(result['corrected_text'], 'हावा पानी ढुङ्गा माटो')
        self.assertEqual(len(result['changes']), 2)

    def test_context_bigram_recovers_badly_garbled_word(self):
        from .corrector import correct_text

        # 'सराको' is 4 plain edits from 'सूर्यको': only the known bigram
        # (सूर्यको, किरण) makes the swap safe.
        result = correct_text('वनजङ्गल, सराको किरण')
        self.assertIn('सूर्यको किरण', result['corrected_text'])

    def test_valid_words_are_left_alone(self):
        from .corrector import correct_text

        # Real Nepali words that are NOT in the curated vocab must not be
        # "corrected" into other words (regression: सुदूर -> सदैव, हाकिम -> दाम).
        raw = 'सुदूर पश्चिमका हाकिम र लेखा अधिकृतको मोबाइल जफत अनुरोध'
        self.assertEqual(correct_text(raw)['corrected_text'], raw)


class TextQualityTests(TestCase):
    def test_valid_text_scores_high_and_garbage_low(self):
        from .corrector import text_quality

        good = text_quality('राष्ट्रिय सतर्कता केन्द्रको अनुरोधमा प्रदेश प्रहरीले कार्यालय')
        bad = text_quality('विद्र्य सत्केता केन्द्रको सुदृश्याईयम प्रवरील निललको पूर्वाधाट मौबल')
        self.assertGreaterEqual(good, 0.9)
        self.assertLess(bad, 0.5)

    def test_too_little_text_gives_no_score(self):
        from .corrector import text_quality

        self.assertIsNone(text_quality(''))
        self.assertIsNone(text_quality('नेपाल 123'))

    def test_quality_levels(self):
        for score, level in ((0.95, 'good'), (0.7, 'fair'), (0.3, 'low'), (None, None)):
            doc = ScannedDocument(text_quality=score)
            self.assertEqual(doc.quality_level, level)


class RescanTests(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._media_dir = tempfile.mkdtemp(prefix='ocr_test_media_')
        cls._override = override_settings(MEDIA_ROOT=cls._media_dir)
        cls._override.enable()

    @classmethod
    def tearDownClass(cls):
        cls._override.disable()
        shutil.rmtree(cls._media_dir, ignore_errors=True)
        super().tearDownClass()

    def _make_doc(self):
        upload = SimpleUploadedFile('a.png', _make_test_image_bytes(), content_type='image/png')
        return ScannedDocument.objects.create(
            title='t',
            doc_type=ScannedDocument.DocType.PRINTED,
            original_image=upload,
            raw_text='old',
            extracted_text='old edited',
            status=ScannedDocument.Status.PROCESSED,
            engine_used='tesseract',
        )

    @patch('scanner.services.extract_with_surya')
    def test_rescan_reuses_stored_image_and_replaces_result(self, mock_surya):
        mock_surya.return_value = {'text': 'राष्ट्रिय सतर्कता केन्द्रको अनुरोधमा', 'confidence': None}
        doc = self._make_doc()
        resp = self.client.post(
            reverse('scanner:rescan', args=[doc.pk]),
            {'doc_type': 'handwritten', 'engine': 'surya'},
        )
        self.assertRedirects(resp, reverse('scanner:detail', args=[doc.pk]))
        doc.refresh_from_db()
        self.assertEqual(ScannedDocument.objects.count(), 1)  # no new upload
        self.assertEqual(doc.engine_used, 'surya')
        self.assertEqual(doc.doc_type, 'handwritten')
        self.assertEqual(doc.extracted_text, 'राष्ट्रिय सतर्कता केन्द्रको अनुरोधमा')
        self.assertGreaterEqual(doc.text_quality, 0.9)

    @patch('scanner.services.extract_with_surya')
    def test_rescan_twice_does_not_leave_orphan_processed_files(self, mock_surya):
        import os

        mock_surya.return_value = {'text': 'नेपाली पाठ', 'confidence': None}
        own_media = tempfile.mkdtemp(prefix='ocr_rescan_media_')  # isolated from other tests
        try:
            with override_settings(MEDIA_ROOT=own_media):
                doc = self._make_doc()
                url = reverse('scanner:rescan', args=[doc.pk])
                for _ in range(3):
                    self.client.post(url, {'doc_type': 'handwritten', 'engine': 'surya'})
                files = os.listdir(os.path.join(own_media, 'scans', 'processed'))
                self.assertEqual(len(files), 1, files)
        finally:
            shutil.rmtree(own_media, ignore_errors=True)

    def test_rescan_requires_post(self):
        doc = self._make_doc()
        self.assertEqual(self.client.get(reverse('scanner:rescan', args=[doc.pk])).status_code, 405)

    def test_detail_shows_quality_badge_warning_and_rescan_form(self):
        doc = self._make_doc()
        doc.text_quality = 0.4
        doc.save()
        resp = self.client.get(reverse('scanner:detail', args=[doc.pk]))
        self.assertContains(resp, 'Text quality: 40%')
        self.assertContains(resp, 'badge-low')
        self.assertContains(resp, 'Rescan this image')
        self.assertContains(resp, reverse('scanner:rescan', args=[doc.pk]))


class CorrectorDeterminismTests(TestCase):
    def test_same_input_gives_same_output_across_hash_seeds(self):
        import os
        import subprocess
        import sys

        code = (
            "import django,os;os.environ['DJANGO_SETTINGS_MODULE']='config.settings';django.setup();"
            "from scanner.corrector import correct_text;"
            "print(correct_text('आधकृतको मोबफ्ल जेणा डिमायनी शहिद्रय सतकता पूवाधार तिकासे कमचारी')['corrected_text'])"
        )
        outs = set()
        for seed in ('1', '2', '3'):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env)
            outs.add(r.stdout.strip())
        self.assertEqual(len(outs), 1, outs)


class TidyLinesTests(TestCase):
    def test_strips_indent_and_blank_lines_for_handwriting(self):
        from .services import tidy_lines

        raw = 'पहिलो पङ्क्ति\n\n        दोस्रो पङ्क्ति\n\n        तेस्रो'
        self.assertEqual(tidy_lines(raw, keep_paragraphs=False), 'पहिलो पङ्क्ति\nदोस्रो पङ्क्ति\nतेस्रो')

    def test_keeps_single_paragraph_break_for_printed(self):
        from .services import tidy_lines

        raw = 'क\n\n\n    ख\n    ग'
        self.assertEqual(tidy_lines(raw, keep_paragraphs=True), 'क\n\nख\nग')


class BKTreeTests(TestCase):
    def test_search_matches_brute_force(self):
        from .corrector import BKTree, levenshtein

        words = ['काम', 'कामदार', 'कर्म', 'कमल', 'नाम', 'धाम', 'ग्राम', 'पानी', 'पाती']
        tree = BKTree()
        for w in words:
            tree.add(w)
        for query in ('कान', 'पाटी', 'रम'):
            expected = {w for w in words if levenshtein(query, w) <= 2}
            self.assertEqual({w for w, _ in tree.search(query, 2)}, expected)


class DocumentScannerTests(TestCase):
    def test_detect_and_warp_document_extracts_paper_quad(self):
        import cv2
        import numpy as np
        from .services import detect_and_warp_document

        # Dark table background (600x500) with a bright tilted sheet inside
        canvas = np.full((500, 600, 3), 40, dtype=np.uint8)
        quad = np.array([[100, 80], [490, 95], [510, 420], [85, 405]], dtype=np.int32)
        cv2.fillPoly(canvas, [quad], (240, 240, 240))

        warped = detect_and_warp_document(canvas)
        # Warped result should be smaller than full canvas and mostly bright paper
        self.assertLess(warped.shape[0], 450)
        self.assertLess(warped.shape[1], 550)
        self.assertGreater(float(warped.mean()), 200.0)

    def test_detect_and_warp_falls_back_on_tight_screenshot(self):
        import numpy as np
        from .services import detect_and_warp_document

        screenshot = np.full((120, 200, 3), 255, dtype=np.uint8)
        result = detect_and_warp_document(screenshot)
        self.assertEqual(result.shape, screenshot.shape)


class MetricsTests(TestCase):
    def test_cer_wer_basic(self):
        from .metrics import cer, wer

        self.assertEqual(cer('नेपाल', 'नेपाल'), 0.0)
        self.assertAlmostEqual(wer('म घर जान्छु', 'म घर जान्छ'), 1 / 3)
        self.assertEqual(cer('', 'काम'), 1.0)  # everything deleted

    def test_normalisation_ignores_whitespace_and_zero_width(self):
        from .metrics import cer

        self.assertEqual(cer('नेपाल  \n देश', 'नेपाल देश'), 0.0)
        self.assertEqual(cer('गर्थिन्\u200c', 'गर्थिन्'), 0.0)

    def test_corpus_rate_is_pooled_not_averaged(self):
        from .metrics import corpus_rate

        # 1 error in 2 chars and 0 errors in 98 chars -> 1%, not 25%
        self.assertAlmostEqual(corpus_rate([(1, 2), (0, 98)]), 0.01)


class EvaluationCommandTests(TestCase):
    def test_make_eval_set_and_evaluate_with_mocked_engine(self):
        import cv2
        import numpy as np
        from pathlib import Path
        from django.core.management import call_command
        from io import StringIO

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'sentences.txt').write_text(
                'hw01\tनेपाल एक देश हो ।\nhw02\tमेरो घर काठमाडौंमा छ ।\nhw03\tशिक्षा जीवनको आधार हो ।\n',
                encoding='utf-8',
            )
            call_command('make_eval_set', dir=str(root), stdout=StringIO())
            self.assertEqual((root / 'handwritten' / 'hw02.txt').read_text(encoding='utf-8').strip(),
                             'मेरो घर काठमाडौंमा छ ।')
            self.assertTrue((root / 'WRITE_THESE.md').exists())

            # fake "photos" for the 3 handwritten sentences
            for i in (1, 2, 3):
                cv2.imwrite(str(root / 'handwritten' / f'hw0{i}.jpg'), np.full((20, 40, 3), 255, np.uint8))

            calls = []

            def fake_engine(engine, path):
                calls.append(path)
                ref = Path(path).with_suffix('.txt').read_text(encoding='utf-8')
                return None, {'text': ref.strip(), 'confidence': None}  # perfect OCR

            out = StringIO()
            with patch('scanner.management.commands.evaluate_ocr._run_engine', side_effect=fake_engine):
                call_command('evaluate_ocr', dir=str(root), set='handwritten', engines='surya', stdout=out)
                first_run_calls = len(calls)
                call_command('evaluate_ocr', dir=str(root), set='handwritten', engines='surya', stdout=StringIO())
            self.assertEqual(first_run_calls, 3)
            self.assertEqual(len(calls), 3)  # second run came from the cache
            self.assertIn('0.000', out.getvalue())
            self.assertTrue(list((root / 'results').glob('*.csv')))

    def test_split_is_disjoint_and_stable(self):
        from pathlib import Path
        from .management.commands.evaluate_ocr import collect_samples

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for i in range(9):
                (d / f'a{i}.png').write_bytes(b'x')
                (d / f'a{i}.txt').write_text('x', encoding='utf-8')
            tune, test = collect_samples(d, 'tune'), collect_samples(d, 'test')
            self.assertEqual(len(test), 3)
            self.assertFalse(set(tune) & set(test))
            self.assertEqual(len(tune) + len(test), 9)
