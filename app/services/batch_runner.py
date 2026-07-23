import logging
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

from app.services import batch_store
from app.services.keyword_brief import generate_brief
from app.services.rag_retriever import detect_brand, get_brand_context, retrieve_all_chunks, retrieve_context
from app.services.article_generator import generate_article
from app.services.seo_checklist import score_seo
from app.core.supabase_client import supabase

logger = logging.getLogger("batch_runner")

MAX_WORKERS = 2           # dikurangi untuk hindari rate limit
STAGGER_SECONDS = 3.0    # jeda lebih panjang antar request
MAX_ATTEMPTS = 2
MAX_CONTEXT_CHUNKS = 5   # max chunk yang dikirim ke LLM (hindari 413)
BRAND_CONFIDENCE_THRESHOLD = 0.15  # diturunkan agar keyword pendek bisa terdeteksi

_executor = ThreadPoolExecutor(max_workers=MAX_WORKERS, thread_name_prefix="batch-worker")


def submit_batch_job(batch_job_id: UUID) -> None:
    _executor.submit(_run_batch_job, batch_job_id)


def _run_batch_job(batch_job_id: UUID) -> None:
    job = batch_store.get_job(batch_job_id)
    if not job:
        logger.error(f"[batch {batch_job_id}] job tidak ditemukan, batal proses")
        return

    batch_store.mark_job_started(batch_job_id)
    items = batch_store.get_pending_items(batch_job_id)
    logger.info(f"[batch {batch_job_id}] mulai proses {len(items)} item")

    # Brand & context diambil per-keyword di _process_single_item
    # (tidak lagi shared satu brand untuk seluruh batch)
    futures = [
        _executor.submit(_process_item_with_delay, item, idx)
        for idx, item in enumerate(items)
    ]
    for f in futures:
        f.result()

    batch_store.finalize_job(batch_job_id)
    logger.info(f"[batch {batch_job_id}] selesai")


def _process_item_with_delay(item: dict, idx: int) -> None:
    time.sleep(idx * STAGGER_SECONDS if idx < MAX_WORKERS else 0)
    _process_single_item(item)


def _process_single_item(item: dict, attempts: int = None) -> None:
    item_id = item["id"]
    attempts = (attempts if attempts is not None else item.get("attempts", 0)) + 1
    batch_store.mark_item_processing(item_id)

    try:
        # Step 1: Deteksi brand dari keyword secara otomatis
        brand_name, confidence = detect_brand(item["keyword_seo"], confidence_threshold=BRAND_CONFIDENCE_THRESHOLD)
        if not brand_name:
            raise ValueError(
                f"Brand tidak terdeteksi untuk keyword '{item['keyword_seo']}'. "
                f"Pastikan reference_chunks sudah diingest untuk brand yang relevan."
            )

        # Simpan brand yang terdeteksi ke DB
        batch_store.mark_item_brand(item_id, brand_name, confidence)
        logger.info(
            f"[item {item_id}] brand terdeteksi: '{brand_name}' "
            f"(confidence: {confidence:.2f})"
        )

        # Step 2: Ambil context brand — batasi chunk agar tidak overflow context window (413)
        # Gunakan retrieve_context (semantic similarity) jika chunk banyak,
        # fallback ke retrieve_all_chunks hanya jika jumlah total chunk sedikit.
        all_chunks = retrieve_all_chunks(brand=brand_name)
        if len(all_chunks) > MAX_CONTEXT_CHUNKS:
            # Gunakan top-K yang paling relevan dengan keyword ini
            context_chunks = retrieve_context(
                primary_keyword=item["keyword_seo"],
                brand=brand_name,
                top_k=MAX_CONTEXT_CHUNKS,
            )
        else:
            context_chunks = all_chunks

        brand_context = get_brand_context(brand=brand_name, max_chunks=MAX_CONTEXT_CHUNKS)

        # Step 3: Generate brief dengan brand context dinamis
        brief = generate_brief(
            keyword_seo=item["keyword_seo"],
            brand_name=brand_name,
            brand_context=brand_context,
        )

        # Step 4: Generate artikel
        draft = generate_article(
            brief=brief,
            context_chunks=context_chunks,
            brand_name=brand_name,
            brand_context=brand_context,
        )

        # Step 5: SEO check & simpan
        seo_result = score_seo(draft, brief["primary_keyword"])
        article_res = (
            supabase.table("draft_articles")
            .insert({
                "keyword": brief["primary_keyword"],
                "brand": brand_name,
                "draft_content": draft,
                "seo_checklist": seo_result,
                "status": "pending",
            })
            .execute()
        )
        article_id = article_res.data[0]["id"]
        batch_store.mark_item_success(item_id, article_id)

    except Exception as e:
        logger.exception(f"[item {item_id}] gagal: {e}")
        if attempts < MAX_ATTEMPTS:
            wait = 2 ** attempts  # exponential backoff: 2s, 4s
            logger.info(f"[item {item_id}] retry ke-{attempts} dalam {wait}s")
            time.sleep(wait)
            try:
                _process_single_item(item, attempts=attempts)
                return
            except Exception:
                pass
        batch_store.mark_item_failed(item_id, str(e), attempts)