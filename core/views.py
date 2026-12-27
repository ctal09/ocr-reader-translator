from django.http import JsonResponse
from django.shortcuts import render


def home(request):
    """Render the main dashboard for Nepali OCR & Translation."""
    return render(request, 'core/home.html')


def health_check(request):
    """Lightweight health endpoint for monitoring."""
    return JsonResponse({'status': 'ok'})
