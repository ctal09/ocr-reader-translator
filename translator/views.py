from django.http import JsonResponse
from django.views.decorators.http import require_GET

from .models import TranslationRecord


@require_GET
def translation_list(request):
    """Return recent translations as JSON (starter endpoint)."""
    records = list(
        TranslationRecord.objects.values(
            'id', 'source_lang', 'target_lang', 'engine', 'created_at'
        )[:20]
    )
    return JsonResponse({'translations': records})
