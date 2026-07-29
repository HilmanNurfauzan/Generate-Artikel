import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException
from app.core.supabase_client import supabase
from app.models.schemas import ArticleUpdateRequest, RejectRequest
from app.services.article_ingester import ingest_approved_article
from app.services.article_generator import revise_article

logger = logging.getLogger("articles_route")
router = APIRouter()


@router.get("/articles", summary="List semua draft artikel")
def list_articles(status: str = None):
    """
    Ambil daftar artikel dari Supabase.
    Filter opsional: ?status=pending
    Brand sudah otomatis dari config BRAND_NAME.
    """
    try:
        query = supabase.table("draft_articles").select(
            "*").order("created_at", desc=True)

        if status:
            query = query.eq("status", status)

        result = query.execute()
        return {"articles": result.data, "count": len(result.data)}
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Supabase error: {str(e)}")


@router.get("/articles/{article_id}", summary="Detail satu artikel")
def get_article(article_id: str):
    """Ambil detail lengkap satu artikel berdasarkan ID."""
    result = supabase.table("draft_articles").select(
        "*").eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return result.data[0]


@router.patch("/articles/{article_id}", summary="Update konten atau status artikel")
def update_article(article_id: str, payload: ArticleUpdateRequest):
    """
    Update draft artikel (revisi konten dan/atau ubah status).
    Status valid: pending | revised | approved | rejected | published
    """
    VALID_STATUSES = {"pending", "revised",
                      "approved", "rejected", "published"}

    if payload.status and payload.status not in VALID_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Status tidak valid. Pilihan: {', '.join(VALID_STATUSES)}"
        )

    # Hanya update field yang dikirim (exclude None)
    update_data = payload.model_dump(exclude_none=True)
    if not update_data:
        raise HTTPException(
            status_code=400, detail="Tidak ada data yang dikirim untuk diupdate")

    result = supabase.table("draft_articles").update(
        update_data).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel berhasil diupdate", "article": result.data[0]}


@router.delete("/articles/{article_id}", summary="Hapus artikel")
def delete_article(article_id: str):
    """Hapus artikel draft dari database."""
    result = supabase.table("draft_articles").delete().eq(
        "id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    return {"message": "Artikel berhasil dihapus"}


@router.post("/articles/{article_id}/approve", summary="Approve artikel")
def approve_article(article_id: str, background_tasks: BackgroundTasks):
    """
    Shortcut: set status artikel menjadi 'approved'.
    Setelah approve, artikel otomatis di-ingest ke reference_chunks
    agar bisa dijadikan referensi RAG untuk generate artikel berikutnya.
    """
    # Set status approved
    result = supabase.table("draft_articles").update(
        {"status": "approved"}).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    article = result.data[0]

    # Ingest artikel ke reference database di background (tidak blocking response)
    background_tasks.add_task(
        ingest_approved_article,
        article_id=article_id,
        brand=article.get("brand", ""),
        markdown_content=article.get("draft_content", ""),
        title=article.get("title"),
    )

    logger.info(
        "Article approved — id=%s, keyword=%s, brand=%s, title=%s",
        article_id, article.get("keyword", ""), article.get("brand", ""),
        article.get("title", ""),
    )

    return {
        "message": "Artikel disetujui dan sedang di-ingest ke referensi",
        "article": article,
    }


@router.post("/articles/{article_id}/reject", summary="Reject artikel dengan catatan")
def reject_article(article_id: str, payload: RejectRequest, background_tasks: BackgroundTasks):
    """
    Reject artikel dengan menyimpan catatan admin, lalu otomatis regenerate
    artikel di background menggunakan catatan tersebut.

    Flow:
    1. Set status = 'rejected' + simpan admin_notes
    2. Di background: kirim artikel asli + catatan admin ke LLM untuk revisi
    3. Update konten dengan hasil revisi, set status = 'revised'
    """
    update_data = {
        "status": "rejected",
        "admin_notes": payload.admin_notes,
    }
    result = supabase.table("draft_articles").update(
        update_data).eq("id", article_id).execute()

    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    article = result.data[0]

    logger.info(
        "Article rejected — id=%s, keyword=%s, notes=%s",
        article_id, article.get("keyword", ""),
        payload.admin_notes[:80] if payload.admin_notes else "",
    )

    # Auto-regenerate di background
    background_tasks.add_task(
        _auto_regenerate,
        article_id=article_id,
        article=article,
        admin_notes=payload.admin_notes,
    )

    return {
        "message": "Artikel ditolak. Regenerasi otomatis sedang berjalan di background.",
        "article": article,
    }


def _auto_regenerate(article_id: str, article: dict, admin_notes: str) -> None:
    """
    Background task: regenerate article after rejection.
    Dipanggil otomatis setelah reject. Jika gagal, artikel tetap berstatus 'rejected'
    sehingga admin bisa retry manual.
    """
    try:
        original_content = article.get("draft_content", "")
        brand = article.get("brand", "")
        keyword = article.get("keyword", "")

        if not original_content:
            logger.warning(
                "Auto-regenerate skipped — id=%s, no content to revise", article_id
            )
            return

        revised = revise_article(
            original_markdown=original_content,
            admin_notes=admin_notes,
            brand_name=brand,
            primary_keyword=keyword,
        )

        update_data = {
            "draft_content": revised["markdown"],
            "content_html": revised["html"],
            "status": "revised",
        }
        supabase.table("draft_articles").update(
            update_data).eq("id", article_id).execute()

        logger.info(
            "Auto-regenerate completed — id=%s, keyword=%s, brand=%s",
            article_id, keyword, brand,
        )
    except Exception as exc:
        logger.error(
            "Auto-regenerate failed — id=%s, error=%s", article_id, str(exc)
        )


@router.post("/articles/{article_id}/regenerate", summary="Regenerate artikel yang di-reject")
def regenerate_article(article_id: str):
    """
    Regenerate artikel yang sudah di-reject menggunakan catatan admin.

    Flow:
    1. Fetch artikel asli + admin_notes dari database
    2. Kirim ke LLM untuk direvisi berdasarkan catatan admin
    3. Update konten artikel dengan hasil revisi
    4. Set status ke 'revised'
    """
    # Fetch artikel asli
    result = supabase.table("draft_articles").select(
        "*").eq("id", article_id).execute()
    if not result.data:
        raise HTTPException(status_code=404, detail="Artikel tidak ditemukan")

    article = result.data[0]
    admin_notes = article.get("admin_notes")
    original_content = article.get("draft_content", "")
    brand = article.get("brand", "")
    keyword = article.get("keyword", "")

    if not admin_notes:
        raise HTTPException(
            status_code=400,
            detail="Artikel tidak memiliki catatan admin. Reject artikel terlebih dahulu dengan catatan."
        )

    if not original_content:
        raise HTTPException(
            status_code=400,
            detail="Artikel tidak memiliki konten untuk direvisi."
        )

    # Revisi artikel menggunakan LLM
    try:
        revised = revise_article(
            original_markdown=original_content,
            admin_notes=admin_notes,
            brand_name=brand,
            primary_keyword=keyword,
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Gagal merevisi artikel: {str(e)}"
        )

    # Update artikel dengan hasil revisi
    update_data = {
        "draft_content": revised["markdown"],
        "content_html": revised["html"],
        "status": "revised",
    }
    update_result = supabase.table("draft_articles").update(
        update_data).eq("id", article_id).execute()

    if not update_result.data:
        raise HTTPException(
            status_code=500, detail="Gagal menyimpan hasil revisi")

    logger.info(
        "Article regenerated — id=%s, keyword=%s, brand=%s, notes=%s",
        article_id, keyword, brand, admin_notes[:80] if admin_notes else "",
    )

    return {
        "message": "Artikel berhasil direvisi berdasarkan catatan admin",
        "article": update_result.data[0],
    }
