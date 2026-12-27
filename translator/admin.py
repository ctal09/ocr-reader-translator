from django.contrib import admin

from .models import TranslationRecord


@admin.register(TranslationRecord)
class TranslationRecordAdmin(admin.ModelAdmin):
    list_display = ('id', 'source_lang', 'target_lang', 'engine', 'created_at')
    list_filter = ('source_lang', 'target_lang', 'engine')
    search_fields = ('source_text', 'translated_text')
