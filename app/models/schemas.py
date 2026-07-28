from datetime import datetime
from typing import Optional
from uuid import UUID
from pydantic import BaseModel


class KeywordBrief(BaseModel):
    primary_keyword: str
    lsi_keywords: list[str]
    search_intent: str
    target_audience: str


class ArticleBase(BaseModel):
    keyword: str
    brand: str  # tetap ada, tapi selalu diisi otomatis dari config.BRAND_NAME
    draft_content: str


class ArticleCreate(ArticleBase):
    seo_checklist: dict


class ArticleResponse(ArticleBase):
    id: UUID
    seo_checklist: dict
    status: str
    created_at: datetime


class ArticleUpdateRequest(BaseModel):
    draft_content: Optional[str] = None
    status: Optional[str] = None
    admin_notes: Optional[str] = None


class RejectRequest(BaseModel):
    admin_notes: str


class RegenerateRequest(BaseModel):
    """Request untuk regenerate artikel yang sudah di-reject."""
    pass  # Tidak perlu body, admin_notes sudah tersimpan di artikel


class UploadResponse(BaseModel):
    message: str
    total_processed: int
    total_failed: int
