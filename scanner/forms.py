from django import forms

from .models import ScannedDocument


ENGINE_CHOICES = [
    ('auto', 'Auto (printed -> Tesseract, handwritten -> Surya)'),
    ('tesseract', 'Tesseract'),
    ('easyocr', 'EasyOCR (fast, weak on handwriting)'),
    ('surya', 'Surya (slow on CPU, best for handwriting)'),
]


class ScannedDocumentForm(forms.ModelForm):
    """Upload form for printed or handwritten Nepali documents."""

    engine = forms.ChoiceField(
        choices=ENGINE_CHOICES,
        initial='auto',
        label='OCR Engine',
        widget=forms.RadioSelect(),
    )

    class Meta:
        model = ScannedDocument
        fields = ['title', 'doc_type', 'original_image']
        widgets = {
            'title': forms.TextInput(
                attrs={'placeholder': 'Optional document title (e.g. Nepali Notice)'}
            ),
            'doc_type': forms.RadioSelect(),
        }
        labels = {
            'title': 'Title (optional)',
            'doc_type': 'Document Type',
            'original_image': 'Upload Image',
        }


class RescanForm(forms.Form):
    """Re-run OCR on an already uploaded image (optionally with another engine/type)."""

    doc_type = forms.ChoiceField(
        choices=ScannedDocument.DocType.choices, label='Document type'
    )
    engine = forms.ChoiceField(choices=ENGINE_CHOICES, label='Engine')
