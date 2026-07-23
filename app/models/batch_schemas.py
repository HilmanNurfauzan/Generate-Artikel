from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel


class BatchJobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    PARTIAL_FAILED = "partial_failed"
    FAILED = "failed"


class BatchItemStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    SUCCESS = "success"
    FAILED = "failed"


class BatchJobItemResponse(BaseModel):
    id: UUID
    keyword_seo: str
    status: BatchItemStatus
    detected_brand: Optional[str] = None
    brand_confidence: Optional[float] = None
    error_message: Optional[str] = None
    article_id: Optional[UUID] = None
    attempts: int


class BatchJobResponse(BaseModel):
    id: UUID
    status: BatchJobStatus
    total_items: int
    completed_items: int
    failed_items: int
    source_filename: Optional[str] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    @property
    def progress_percent(self) -> float:
        if self.total_items == 0:
            return 0.0
        return round(
            (self.completed_items + self.failed_items) / self.total_items * 100, 1
        )


class UploadAcceptedResponse(BaseModel):
    batch_job_id: UUID
    total_items: int
    status: BatchJobStatus
    message: str = "Batch job diterima dan sedang diproses"