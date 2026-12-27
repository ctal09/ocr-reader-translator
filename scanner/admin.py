from django.contrib import admin

from .models import ScannedDocument


@admin.register(ScannedDocument)
class ScannedDocumentAdmin(admin.ModelAdmin):
    list_display = (
        'id',
        'title',
        'doc_type',
        'engine_used',
        'status',
        'confidence_score',
        'text_quality',
        'created_at',
    )
    list_filter = ('doc_type', 'engine_used', 'status', 'created_at')
    search_fields = ('title', 'extracted_text')
