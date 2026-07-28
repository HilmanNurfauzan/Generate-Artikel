import logging
import os
import tempfile
from typing import Optional
from fastapi import APIRouter, UploadFile, HTTPException
from app.services.excel_parser import parse_excel
from app.services import batch_store
from app.services.batch_runner import submit_batch_job
from app.models.batch_schemas import UploadAcceptedResponse, BatchJobStatus

logger = logging.getLogger("upload_route")
router = APIRouter()


@router.post(
    "/upload",
    summary="Upload Excel/CSV dan queue batch generate artikel SEO",
    response_model=UploadAcceptedResponse,
    status_code=202,
)
async def upload_excel(
    file: UploadFile,
    total_articles: Optional[int] = None,
):
    """
    Upload Excel/CSV berisi keyword SEO dan memulai proses generate batch.

    Args:
        file:           File Excel (.xlsx/.xls) atau CSV berisi daftar keyword.
        total_articles: Total artikel yang ingin dihasilkan (opsional).
                        Sistem otomatis membagi rata ke semua keyword.
                        Contoh: 5 keyword + total_articles=20 → 4 artikel/keyword.
                        Jika tidak diisi, default 1 artikel per keyword.
    """
    if not file.filename.endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(
            status_code=400,
            detail="File harus berformat Excel (.xlsx / .xls) atau CSV (.csv)"
        )

    # Clamp total_articles agar tidak berlebihan (max 50)
    if total_articles:
        total_articles = max(1, min(total_articles, 50))

    # Simpan ke temp file — cross-platform, bekerja di Windows maupun Linux
    suffix = os.path.splitext(file.filename)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        temp_path = tmp.name

    try:
        keywords = parse_excel(temp_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        os.unlink(temp_path)

    # Buat batch job + semua item di Supabase
    batch_job_id = batch_store.create_batch_job(
        keywords=keywords,
        source_filename=file.filename,
        total_articles=total_articles,
    )

    # Submit ke thread pool — langsung return, proses jalan di background
    submit_batch_job(batch_job_id)

    # Hitung total artikel aktual (bisa berbeda jika total_articles tidak rata dibagi)
    n_keywords = len(keywords)
    if total_articles and total_articles > n_keywords:
        actual_total = total_articles
        per_kw = total_articles // n_keywords
        message = (
            f"{n_keywords} keyword diterima. "
            f"Target {actual_total} artikel (~{per_kw} artikel/keyword)."
        )
    else:
        actual_total = n_keywords
        message = f"{n_keywords} keyword diterima dan sedang diproses di background"

    logger.info(
        "Upload accepted — file=%s, keywords=%d, total_articles=%d, batch_id=%s",
        file.filename, n_keywords, actual_total, batch_job_id,
    )

    return UploadAcceptedResponse(
        batch_job_id=batch_job_id,
        total_items=actual_total,
        status=BatchJobStatus.QUEUED,
        message=message,
    )
