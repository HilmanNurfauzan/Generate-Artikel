import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.models.batch_schemas import BatchJobResponse, BatchJobItemResponse
from app.services import batch_store
from app.services.batch_runner import submit_batch_job

logger = logging.getLogger("batches_route")
router = APIRouter(prefix="/api/batches", tags=["batches"])


@router.get("/{batch_job_id}", response_model=BatchJobResponse)
def get_batch_status(batch_job_id: UUID):
    job = batch_store.get_job(batch_job_id)
    if not job:
        raise HTTPException(
            status_code=404, detail="Batch job tidak ditemukan")
    return job


@router.get("/{batch_job_id}/items", response_model=list[BatchJobItemResponse])
def get_batch_items(batch_job_id: UUID):
    job = batch_store.get_job(batch_job_id)
    if not job:
        raise HTTPException(
            status_code=404, detail="Batch job tidak ditemukan")
    return batch_store.get_job_items(batch_job_id)


@router.post("/{batch_job_id}/retry-failed")
def retry_failed_items(batch_job_id: UUID):
    job = batch_store.get_job(batch_job_id)
    if not job:
        raise HTTPException(
            status_code=404, detail="Batch job tidak ditemukan")

    reset_count = batch_store.reset_failed_items_to_pending(batch_job_id)
    if reset_count == 0:
        return {"message": "Tidak ada item berstatus failed untuk di-retry"}

    submit_batch_job(batch_job_id)
    logger.info("Batch retry — batch_id=%s, reset_count=%d",
                batch_job_id, reset_count)
    return {"message": f"{reset_count} item di-retry", "batch_job_id": batch_job_id}
