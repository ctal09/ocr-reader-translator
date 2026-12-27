from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_GET, require_POST

from .forms import RescanForm, ScannedDocumentForm
from .models import ScannedDocument
from .services import process_document


def scan_upload(request):
    """Handle document image upload and run hybrid Nepali OCR."""
    if request.method == 'POST':
        form = ScannedDocumentForm(request.POST, request.FILES)
        if form.is_valid():
            document = form.save()
            process_document(document, engine=form.cleaned_data['engine'])
            if document.status == ScannedDocument.Status.PROCESSED:
                messages.success(
                    request,
                    f'OCR completed using {document.engine_used}.',
                )
            else:
                messages.error(
                    request,
                    'OCR processing failed. Please try a clearer image.',
                )
            return redirect('scanner:detail', pk=document.pk)
    else:
        form = ScannedDocumentForm()

    recent_scans = ScannedDocument.objects.all()[:10]
    return render(
        request,
        'scanner/upload.html',
        {'form': form, 'recent_scans': recent_scans},
    )


def scan_detail(request, pk):
    """Display original/processed images and extracted Nepali text."""
    document = get_object_or_404(ScannedDocument, pk=pk)

    if request.method == 'POST':
        updated_text = request.POST.get('extracted_text', '')
        document.extracted_text = updated_text
        document.save(update_fields=['extracted_text', 'updated_at'])
        messages.success(request, 'Extracted text saved.')
        return redirect('scanner:detail', pk=document.pk)

    confidence_pct = (
        round(document.confidence_score * 100, 1)
        if document.confidence_score is not None
        else None
    )
    rescan_form = RescanForm(
        initial={
            'doc_type': document.doc_type,
            'engine': document.engine_used if document.engine_used else 'auto',
        }
    )
    return render(
        request,
        'scanner/detail.html',
        {
            'document': document,
            'confidence_pct': confidence_pct,
            'rescan_form': rescan_form,
        },
    )


@require_POST
def scan_rescan(request, pk):
    """Re-run OCR on the stored image; no re-upload needed."""
    document = get_object_or_404(ScannedDocument, pk=pk)
    form = RescanForm(request.POST)
    if form.is_valid():
        document.doc_type = form.cleaned_data['doc_type']
        process_document(document, engine=form.cleaned_data['engine'])
        if document.status == ScannedDocument.Status.PROCESSED:
            messages.success(request, f'Rescanned using {document.engine_used}.')
        else:
            messages.error(request, 'Rescan failed. Try another engine.')
    else:
        messages.error(request, 'Invalid rescan options.')
    return redirect('scanner:detail', pk=document.pk)


@require_GET
def scan_list(request):
    """Return recent scanned documents as JSON."""
    scans = list(
        ScannedDocument.objects.values(
            'id',
            'title',
            'doc_type',
            'engine_used',
            'processing_seconds',
            'status',
            'confidence_score',
            'text_quality',
            'created_at',
        )[:20]
    )
    return JsonResponse({'scans': scans})
