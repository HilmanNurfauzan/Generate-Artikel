from fastapi import APIRouter, HTTPException
from app.core.supabase_client import supabase
from app.models.schemas import ArticleUpdateRequest

router = APIRouter()


@router.get("/articles", summary="List semua draft artikel")
def list_articles(status: str = None):
    """
    Ambil daftar artikel dari Supabase.
    Filter opsional: ?status=pending
    Brand sudah otomatis dari config BRAND_NAME.
    """
    try:
        query = supabase.table("draft_articles").select("*").order("created_at", desc=True)

        if status:
            query = query.eq("status", status)

        result = query.execute()
        return {"articles": result.data, "count": len(result.data)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Supabase error: {str(e)}")



@router.get("/articles/{article_id}", summary="Detail satu artikel")
def get_article(article_id: str):
    """Ambil detail lengkap satu artikel berdasarkan ID."""
    result = supabase.table("draft_articles").select("*").eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return result.data[0]


@router.patch("/articles/{article_id}", summary="Update konten atau status artikel")
def update_article(article_id: str, payload: ArticleUpdateRequest):
    """
    Update draft artikel (revisi konten dan/atau ubah status).
    Status valid: pending | revised | approved | rejected | published
    """
    VALID_STATUSES = {"pending", "revised", "approved", "rejected", "published"}

    if payload.status and payload.status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Status tidak valid. Pilihan: {', '.join(VALID_STATUSES)}"
        )

    # Hanya update field yang dikirim (exclude None)
    update_data = payload.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(status_code=400, detail="Tidak ada data yang dikirim untuk diupdate")

    result = supabase.table("draft_articles").update(update_data).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel berhasil diupdate", "article": result.data[0]}


@router.delete("/articles/{article_id}", summary="Hapus artikel")
def delete_article(article_id: str):
    """Hapus artikel draft dari database."""
    result = supabase.table("draft_articles").delete().eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel berhasil dihapus"}


@router.post("/articles/{article_id}/approve", summary="Approve artikel")
def approve_article(article_id: str):
    """Shortcut: set status artikel menjadi 'approved'."""
    result = supabase.table("draft_articles").update({"status": "approved"}).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel disetujui", "article": result.data[0]}


@router.post("/articles/{article_id}/reject", summary="Reject artikel")
def reject_article(article_id: str):
    """Shortcut: set status artikel menjadi 'rejected'."""
    result = supabase.table("draft_articles").update({"status": "rejected"}).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel ditolak", "article": result.data[0]}
