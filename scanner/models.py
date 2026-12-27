from django.db import models

from core.models import TimeStampedModel


class ScannedDocument(TimeStampedModel):
    """Stores an uploaded document image and its extracted Nepali OCR text."""

    class DocType(models.TextChoices):
        PRINTED = 'printed', 'Printed Document'
        HANDWRITTEN = 'handwritten', 'Handwritten Notes'

    class Status(models.TextChoices):
        PENDING = 'pending', 'Pending'
        PROCESSED = 'processed', 'Processed'
        FAILED = 'failed', 'Failed'

    title = models.CharField(max_length=255, blank=True)
    doc_type = models.CharField(
        max_length=20,
        choices=DocType.choices,
        default=DocType.PRINTED,
    )
    original_image = models.ImageField(upload_to='scans/original/')
    processed_image = models.ImageField(
        upload_to='scans/processed/',
        blank=True,
        null=True,
    )
    raw_text = models.TextField(blank=True)
    extracted_text = models.TextField(blank=True)
    confidence_score = models.FloatField(blank=True, null=True)
    text_quality = models.FloatField(
        blank=True,
        null=True,
        help_text='Share of raw OCR words found in the Nepali dictionary (0-1).',
    )
    engine_used = models.CharField(max_length=30, blank=True)
    processing_seconds = models.FloatField(blank=True, null=True)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
    )

    class Meta:
        ordering = ['-created_at']

    QUALITY_GOOD = 0.80
    QUALITY_FAIR = 0.60

    @property
    def quality_level(self):
        """'good' / 'fair' / 'low', or None when there is no score."""
        if self.text_quality is None:
            return None
        if self.text_quality >= self.QUALITY_GOOD:
            return 'good'
        if self.text_quality >= self.QUALITY_FAIR:
            return 'fair'
        return 'low'

    @property
    def text_quality_pct(self):
        return None if self.text_quality is None else round(self.text_quality * 100)

    def __str__(self):
        return self.title or f'Scan #{self.pk}'
