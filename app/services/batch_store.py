"""
Layer akses data batch queue. Semua state di Supabase (bukan in-memory)
supaya thread-safe dan survive restart proses.
"""

from datetime import datetime, timezone
from typing import Optional
from uuid import UUID

from app.core.supabase_client import supabase


def create_batch_job(
    keywords: list[dict],
    source_filename: Optional[str] = None,
    total_articles: Optional[int] = None,
) -> UUID:
    """
    Membuat batch job baru dan item-itemnya di database.

    Args:
        keywords:        List dict dengan key 'keyword_seo'.
        source_filename: Nama file Excel/CSV asli (opsional).
        total_articles:  Total artikel yang ingin dihasilkan.
                         Sistem otomatis membagi rata ke semua keyword.
                         Contoh: 20 artikel / 5 keyword = 4 per keyword.
                         Jika None, default = jumlah keyword (1 artikel per keyword).

    Returns:
        UUID batch job yang baru dibuat.
    """
    n_keywords = len(keywords)

    # Hitung articles_per_keyword dari total_articles
    if total_articles and total_articles > n_keywords:
        articles_per_keyword = total_articles // n_keywords
        # Sisa pembagian ditambahkan ke keyword pertama
        remainder = total_articles % n_keywords
    else:
        articles_per_keyword = 1
        remainder = 0

    total_items = (n_keywords * articles_per_keyword) + remainder

    job_res = (
        supabase.table("batch_jobs")
        .insert(
            {
                "status": "queued",
                "total_items": total_items,
                "source_filename": source_filename,
                "articles_per_keyword": articles_per_keyword,
                "total_articles": total_articles,
            }
        )
        .execute()
    )
    batch_job_id = job_res.data[0]["id"]

    # Buat item: setiap keyword di-loop N kali dengan variation_index berbeda
    # Keyword pertama mendapat +remainder item ekstra (jika pembagian tidak rata)
    item_rows = []
    for kw_idx, kw in enumerate(keywords):
        # Keyword pertama mendapat sisa pembagian (jika ada)
        n_articles = articles_per_keyword + (1 if kw_idx < remainder else 0)
        for variation_idx in range(1, n_articles + 1):
            item_rows.append({
                "batch_job_id": batch_job_id,
                "keyword_seo": kw["keyword_seo"],
                "status": "pending",
                "variation_index": variation_idx,
            })

    supabase.table("batch_job_items").insert(item_rows).execute()

    return batch_job_id


def get_pending_items(batch_job_id: UUID) -> list[dict]:
    res = (
        supabase.table("batch_job_items")
        .select("*")
        .eq("batch_job_id", str(batch_job_id))
        .eq("status", "pending")
        .execute()
    )
    return res.data


def mark_item_processing(item_id: UUID) -> None:
    supabase.table("batch_job_items").update(
        {"status": "processing", "updated_at": _now()}
    ).eq("id", str(item_id)).execute()


def mark_item_brand(item_id: UUID, brand: str, confidence: float) -> None:
    """Simpan brand yang terdeteksi otomatis ke batch_job_items."""
    supabase.table("batch_job_items").update({
        "detected_brand": brand,
        "brand_confidence": round(confidence, 4),
        "updated_at": _now(),
    }).eq("id", str(item_id)).execute()


def mark_item_success(item_id: UUID, article_id: UUID) -> None:
    supabase.table("batch_job_items").update(
        {"status": "success", "article_id": str(
            article_id), "updated_at": _now()}
    ).eq("id", str(item_id)).execute()


def mark_item_failed(item_id: UUID, error_message: str, attempts: int) -> None:
    supabase.table("batch_job_items").update(
        {
            "status": "failed",
            "error_message": error_message[:500],
            "attempts": attempts,
            "updated_at": _now(),
        }
    ).eq("id", str(item_id)).execute()


def mark_job_started(batch_job_id: UUID) -> None:
    supabase.table("batch_jobs").update(
        {"status": "processing", "started_at": _now()}
    ).eq("id", str(batch_job_id)).execute()


def finalize_job(batch_job_id: UUID) -> None:
    items = (
        supabase.table("batch_job_items")
        .select("status")
        .eq("batch_job_id", str(batch_job_id))
        .execute()
        .data
    )
    completed = sum(1 for i in items if i["status"] == "success")
    failed = sum(1 for i in items if i["status"] == "failed")

    if failed == 0:
        final_status = "completed"
    elif completed == 0:
        final_status = "failed"
    else:
        final_status = "partial_failed"

    supabase.table("batch_jobs").update(
        {
            "status": final_status,
            "completed_items": completed,
            "failed_items": failed,
            "finished_at": _now(),
        }
    ).eq("id", str(batch_job_id)).execute()


def get_job(batch_job_id: UUID) -> Optional[dict]:
    res = supabase.table("batch_jobs").select(
        "*").eq("id", str(batch_job_id)).execute()
    return res.data[0] if res.data else None


def get_job_items(batch_job_id: UUID) -> list[dict]:
    res = (
        supabase.table("batch_job_items")
        .select("*")
        .eq("batch_job_id", str(batch_job_id))
        .order("created_at")
        .execute()
    )
    return res.data


def reset_failed_items_to_pending(batch_job_id: UUID) -> int:
    res = (
        supabase.table("batch_job_items")
        .update({"status": "pending", "error_message": None})
        .eq("batch_job_id", str(batch_job_id))
        .eq("status", "failed")
        .execute()
    )
    return len(res.data)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
