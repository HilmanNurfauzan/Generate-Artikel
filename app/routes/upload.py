import os
import tempfile
from fastapi import APIRouter, UploadFile, HTTPException
from app.services.excel_parser import parse_excel
from app.services import batch_store
from app.services.batch_runner import submit_batch_job
from app.models.batch_schemas import UploadAcceptedResponse, BatchJobStatus

router = APIRouter()


@router.post(
    "/upload",
    summary="Upload Excel/CSV dan queue batch generate artikel SEO",
    response_model=UploadAcceptedResponse,
    status_code=202,
)
async def upload_excel(file: UploadFile):
    if not file.filename.endswith((".xlsx", ".xls", ".csv")):
        raise HTTPException(
            status_code=400,
            detail="File harus berformat Excel (.xlsx / .xls) atau CSV (.csv)"
        )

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
    )

    # Submit ke thread pool — langsung return, proses jalan di background
    submit_batch_job(batch_job_id)

    return UploadAcceptedResponse(
        batch_job_id=batch_job_id,
        total_items=len(keywords),
        status=BatchJobStatus.QUEUED,
        message=f"{len(keywords)} keyword diterima dan sedang diproses di background",
    )
