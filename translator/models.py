from django.db import models

from core.models import TimeStampedModel
from scanner.models import ScannedDocument


class TranslationRecord(TimeStampedModel):
    """Stores source text and its translated output."""

    document = models.ForeignKey(
        ScannedDocument,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='translations',
    )
    source_lang = models.CharField(max_length=10, default='ne')
    target_lang = models.CharField(max_length=10, default='en')
    source_text = models.TextField()
    translated_text = models.TextField(blank=True)
    engine = models.CharField(max_length=50, default='nllb-200')

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.source_lang}->{self.target_lang} (#{self.pk})'
