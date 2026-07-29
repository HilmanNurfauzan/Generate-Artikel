import logging
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

from app.services import batch_store
from app.services.keyword_brief import generate_brief
from app.services.brand_detector import detect_brand_auto
from app.services.rag_retriever import (
    get_brand_context,
    retrieve_brand_cta_patterns,
)
from app.services.article_generator import generate_article
from app.services.seo_checklist import score_seo
from app.services.variation_engine import (
    clear_skeleton_cache,
    get_context_for_variation,
    plan_variation_skeletons,
    transform_article,
    _extract_cta_from_markdown,
    _enforce_cta_verbatim,
)
from app.core.supabase_client import supabase
from app.services.qa_gate import evaluate_article_quality, extract_h1

logger = logging.getLogger("batch_runner")

# Konfigurasi concurrency dan rate limiting
MAX_WORKERS = 2
STAGGER_SECONDS = 3.0
MAX_ATTEMPTS = 2
MAX_CONTEXT_CHUNKS = 3
BRAND_CONFIDENCE_THRESHOLD = 0.35

# Maksimal artikel riwayat (batch sebelumnya) yang dijadikan pembanding QA
MAX_PRIOR_SIBLINGS = 20

# Brief cache: hindari generate_brief() berulang untuk keyword yang sama
_brief_cache: dict[str, dict] = {}

_executor = ThreadPoolExecutor(
    max_workers=MAX_WORKERS, thread_name_prefix="batch-worker")


def submit_batch_job(batch_job_id: UUID) -> None:
    """Mengirimkan batch job ke thread pool untuk diproses secara asinkron."""
    _executor.submit(_run_batch_job, batch_job_id)


def _run_batch_job(batch_job_id: UUID) -> None:
    """
    Mengeksekusi seluruh item dalam batch job.

    Items di-group berdasarkan keyword_seo; 1 group diproses sequentially
    (base dulu, lalu transform). Antar-group berjalan concurrent via local
    ThreadPoolExecutor (bukan _executor global) untuk mencegah deadlock.
    """
    job = batch_store.get_job(batch_job_id)
    if not job:
        logger.error(
            f"[batch {batch_job_id}] Job tidak ditemukan di database, proses dibatalkan")
        return

    # Clear caches di awal setiap batch job — mencegah data basi setelah
    # admin re-ingest referensi dan mencegah memory growth tak terbatas.
    _brief_cache.clear()
    clear_skeleton_cache()
    logger.info(f"[batch {batch_job_id}] Caches cleared (brief + skeleton)")

    batch_store.mark_job_started(batch_job_id)
    items = batch_store.get_pending_items(batch_job_id)
    logger.info(f"[batch {batch_job_id}] Memulai proses {len(items)} item")

    # Group items berdasarkan keyword_seo
    groups: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        groups[item["keyword_seo"]].append(item)

    logger.info(
        f"[batch {batch_job_id}] {len(groups)} keyword groups: "
        f"{list(groups.keys())}"
    )

    # Gunakan local ThreadPoolExecutor untuk group execution —
    # BUKAN _executor global (yang juga menjalankan _run_batch_job ini)
    # untuk mencegah deadlock saat 2+ batch berjalan bersamaan.
    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS,
        thread_name_prefix="batch-group",
    ) as group_executor:
        futures = []
        for idx, (keyword, group_items) in enumerate(groups.items()):
            if idx > 0:
                time.sleep(STAGGER_SECONDS)
            future = group_executor.submit(
                _process_keyword_group, group_items, batch_job_id
            )
            futures.append(future)

        for future in futures:
            future.result()

    batch_store.finalize_job(batch_job_id)
    logger.info(f"[batch {batch_job_id}] Batch selesai diproses")


def _process_keyword_group(
    group: list[dict],
    batch_job_id: UUID,
) -> None:
    """
    Proses semua item dalam satu keyword group secara Two-Phase:

    1. Sort by variation_index (ascending).
    2. Item pertama diproses full pipeline sebagai BASE.
    3. Item 2+ ditransformasi dari BASE (Two-Phase Transform).
    4. Jika base gagal → item berikutnya jadi base baru.
    5. Jika transform gagal → fallback ke full generation.
    """
    keyword = group[0]["keyword_seo"]
    group_sorted = sorted(
        group, key=lambda x: x.get("variation_index", 1) or 1)

    logger.info(
        f"[group '{keyword}'] Processing {len(group_sorted)} items "
        f"(indices: {[i.get('variation_index', 1) for i in group_sorted]})"
    )

    # ─── Phase 1: Generate BASE article ──────────────────────────────────
    base_result = None
    base_item_idx = 0

    for idx, item in enumerate(group_sorted):
        base_result = _process_single_item(item)
        base_item_idx = idx
        if base_result is not None:
            logger.info(
                f"[group '{keyword}'] Base article generated from "
                f"variation_index={item.get('variation_index', 1)}"
            )
            break
        logger.warning(
            f"[group '{keyword}'] Base generation failed for "
            f"variation_index={item.get('variation_index', 1)}, "
            f"trying next item as base"
        )

    # Jika semua item gagal sebagai base, tidak ada yang bisa di-transform
    if base_result is None:
        logger.error(
            f"[group '{keyword}'] Semua item gagal diproses sebagai base. "
            f"Group selesai tanpa output."
        )
        return

    # Items yang sudah diproses (sebagai base atau gagal) tidak perlu di-transform
    remaining_items = group_sorted[base_item_idx + 1:]
    if not remaining_items:
        return

    # ─── Fase 2c + Lintas-Batch: kumpulkan pembanding QA & judul terlarang ──
    # Artikel riwayat (batch sebelumnya) ikut jadi pembanding agar batch baru
    # tidak menghasilkan konten/judul kembar dengan artikel yang sudah ada.
    brand = base_result["brand_name"]
    primary_keyword = base_result["brief"]["primary_keyword"]

    # Ekstrak CTA 1x dari artikel base (sudah bersih dari heading) — sumber tunggal untuk semua variasi
    base_cta_block = _extract_cta_from_markdown(base_result["markdown"])
    if base_cta_block:
        logger.info(
            f"[group '{keyword}'] CTA base diekstrak (1x) — "
            f"{len(base_cta_block)} karakter"
        )

    prior_markdowns = _fetch_prior_sibling_markdowns(primary_keyword, brand)
    group_markdowns: list[str] = prior_markdowns + [base_result["markdown"]]

    group_h1_titles: list[str] = []
    for markdown in group_markdowns:
        h1_title = extract_h1(markdown)
        if h1_title:
            group_h1_titles.append(h1_title)

    logger.info(
        f"[group '{keyword}'] Pembanding QA: {len(prior_markdowns)} artikel "
        f"riwayat + 1 base, {len(group_h1_titles)} judul terlarang"
    )

    # ─── Phase 2: Plan skeletons + Transform ─────────────────────────────
    transform_indices = [
        item.get("variation_index", 1) or 1
        for item in remaining_items
    ]

    # Ekstrak skeleton dasar dari base markdown (regex H2)
    base_skeleton = re.findall(
        r"^##\s+(.+)$", base_result["markdown"], re.MULTILINE
    )
    if not base_skeleton:
        base_skeleton = None  # plan_variation_skeletons akan handle fallback

    # Plan semua skeleton sekaligus (1 LLM call)
    skeletons = plan_variation_skeletons(
        brand=brand,
        keyword=keyword,
        variation_indices=transform_indices,
        base_skeleton=base_skeleton,
    )

    logger.info(
        f"[group '{keyword}'] Skeleton plan: "
        f"{len(skeletons)} variations planned"
    )

    # ─── Process transform items ─────────────────────────────────────────
    for item in remaining_items:
        vi = item.get("variation_index", 1) or 1
        skeleton = skeletons.get(vi, base_skeleton or [])

        transformed_markdown = _process_transform_item(
            item=item,
            base=base_result,
            skeleton_headings=skeleton,
            forbidden_titles=list(group_h1_titles),
            sibling_markdowns=list(group_markdowns),
            cta_block=base_cta_block,
        )

        if transformed_markdown is None:
            logger.warning(
                f"[group '{keyword}'] Transform failed for variation {vi}. "
                f"Fallback ke full generation."
            )
            fallback_result = _process_single_item(
                item, sibling_markdowns=list(group_markdowns)
            )
            if fallback_result:
                transformed_markdown = fallback_result["markdown"]

        # A1 + A2: setiap artikel yang berhasil (transform maupun fallback)
        # masuk ke daftar pembanding agar variasi berikutnya tidak kembar
        # dengan SEMUA artikel segrup, bukan hanya base.
        if transformed_markdown:
            group_markdowns.append(transformed_markdown)
            new_h1 = extract_h1(transformed_markdown)
            if new_h1:
                group_h1_titles.append(new_h1)


def _process_single_item(
    item: dict,
    attempts: int = 0,
    sibling_markdowns: list[str] | None = None,
) -> dict | None:
    """
    Pipeline utama per keyword: Detect Brand -> Fetch Context & Structure ->
    Generate Brief -> Generate Article (intent-aware) -> SEO Check -> Save.

    Args:
        item:              Item batch yang diproses.
        attempts:          Jumlah percobaan sebelumnya (untuk retry).
        sibling_markdowns: Pembanding QA gate. None = fetch riwayat dari DB
                           (jalur base/standalone); diberikan = pakai apa
                           adanya (jalur fallback grup, A4 fix).

    Returns:
        Dict berisi {brand_name, confidence, brief, markdown, cta_patterns,
        brand_context} saat sukses, None saat gagal. Return value dipakai
        sebagai base untuk Two-Phase Transform.
    """
    item_id = item["id"]
    current_attempt = attempts + 1
    batch_store.mark_item_processing(item_id)

    # Ambil variation_index dari item (default 1 jika tidak ada)
    variation_index = item.get("variation_index", 1) or 1
    logger.info(
        f"[item {item_id}] Processing keyword='{item['keyword_seo']}', "
        f"variation_index={variation_index}"
    )

    try:
        keyword_seo = item["keyword_seo"]

        # Step 1: Deteksi brand secara otomatis (3-Layer Hybrid)
        brand_name, confidence = detect_brand_auto(
            keyword_seo,
            confidence_threshold=BRAND_CONFIDENCE_THRESHOLD,
        )
        if not brand_name:
            raise ValueError(
                f"Brand tidak terdeteksi untuk keyword '{keyword_seo}'. "
                f"Pastikan reference_chunks sudah diingest untuk brand yang relevan."
            )

        batch_store.mark_item_brand(item_id, brand_name, confidence)
        logger.info(
            f"[item {item_id}] Brand: '{brand_name}' "
            f"(confidence: {confidence:.2f})"
        )

        # Step 2: Ambil RAG context — via variation engine untuk diversifikasi
        context_chunks = get_context_for_variation(
            keyword=keyword_seo,
            brand=brand_name,
            variation_index=variation_index,
            max_chunks=MAX_CONTEXT_CHUNKS,
        )

        brand_context = get_brand_context(
            brand=brand_name, max_chunks=MAX_CONTEXT_CHUNKS)

        # RAG CTA-Aware: Ambil beberapa contoh CTA brand untuk menangkap pola khas
        cta_patterns = retrieve_brand_cta_patterns(brand=brand_name)

        # Step 3: Generate keyword brief (search_intent dianalisis oleh LLM di sini)
        # Gunakan cache agar keyword yang sama tidak di-generate berulang
        cache_key = f"{keyword_seo}:{brand_name}"
        if cache_key in _brief_cache:
            brief = _brief_cache[cache_key]
            logger.info(
                f"[item {item_id}] Brief loaded from cache: {cache_key}")
        else:
            brief = generate_brief(
                keyword_seo=keyword_seo,
                brand_name=brand_name,
                brand_context=brand_context,
            )
            _brief_cache[cache_key] = brief
            logger.info(
                f"[item {item_id}] Brief generated and cached: {cache_key}")

        # Step 4: Generate artikel dengan intent-aware skeleton
        article_output = generate_article(
            brief=brief,
            context_chunks=context_chunks,
            brand_name=brand_name,
            brand_context=brand_context,
            cta_patterns=cta_patterns,
            variation_index=variation_index,
        )

        # Step 5: SEO scoring pada output markdown
        seo_result = score_seo(
            article_output["markdown"], brief["primary_keyword"])

        # Step 6: QA Gate + Simpan (Fase 3)
        # Lintas-batch: jika pembanding tidak diberikan caller, fetch artikel
        # riwayat segrup brand+keyword agar base tidak kembar dengan batch lama
        if sibling_markdowns is None:
            sibling_markdowns = _fetch_prior_sibling_markdowns(
                brief["primary_keyword"], brand_name
            )
            logger.info(
                f"[item {item_id}] Pembanding riwayat: "
                f"{len(sibling_markdowns)} artikel lama"
            )

        article_id = _score_and_save_article(
            article_output=article_output,
            seo_result=seo_result,
            keyword=brief["primary_keyword"],
            brand_name=brand_name,
            content_type=brief.get("search_intent", "informational"),
            item_id=item_id,
            sibling_markdowns=sibling_markdowns,
        )
        logger.info(
            f"[item {item_id}] Artikel berhasil disimpan "
            f"(article_id: {article_id})"
        )

        # Return base result untuk Two-Phase Transform
        return {
            "brand_name": brand_name,
            "confidence": confidence,
            "brief": brief,
            "markdown": article_output["markdown"],
            "cta_patterns": cta_patterns,
            "brand_context": brand_context,
        }

    except Exception as err:
        logger.exception(f"[item {item_id}] Gagal memproses: {err}")

        if current_attempt < MAX_ATTEMPTS:
            wait_seconds = 2 ** current_attempt
            logger.info(
                f"[item {item_id}] Retry ke-{current_attempt} "
                f"dalam {wait_seconds}s..."
            )
            time.sleep(wait_seconds)
            # WAJIB return hasil retry agar base tetap terisi saat retry sukses
            return _process_single_item(
                item,
                attempts=current_attempt,
                sibling_markdowns=sibling_markdowns,
            )

        batch_store.mark_item_failed(item_id, str(err), current_attempt)
        return None


def _process_transform_item(
    item: dict,
    base: dict,
    skeleton_headings: list[str],
    forbidden_titles: list[str] | None = None,
    sibling_markdowns: list[str] | None = None,
    cta_block: str | None = None,
) -> str | None:
    """
    Phase 2: Transform base article ke angle baru untuk variasi.

    Pipeline: mark processing -> mark brand -> context diversification ->
    transform_article() -> score_seo() -> QA gate -> insert draft_articles ->
    mark success.

    Args:
        item:              Item batch yang diproses.
        base:              Hasil base article (dict dari _process_single_item).
        skeleton_headings: Skeleton heading untuk variasi ini.
        forbidden_titles:  H1 artikel segrup yang dilarang ditiru (A1).
        sibling_markdowns: Semua artikel segrup (riwayat + base + variasi
                           sebelumnya) sebagai pembanding QA gate (A2).

    Returns:
        Markdown artikel hasil transform saat sukses (agar caller bisa
        meng-append ke daftar pembanding grup), None saat gagal
        (memicu fallback ke full generation).
    """
    item_id = item["id"]
    variation_index = item.get("variation_index", 1) or 1
    keyword_seo = item["keyword_seo"]

    try:
        batch_store.mark_item_processing(item_id)
        batch_store.mark_item_brand(
            item_id, base["brand_name"], base["confidence"]
        )

        # RAG context diversification untuk variasi ini
        context_chunks = get_context_for_variation(
            keyword=keyword_seo,
            brand=base["brand_name"],
            variation_index=variation_index,
            max_chunks=MAX_CONTEXT_CHUNKS,
        )

        logger.info(
            f"[item {item_id}] Transform variation={variation_index}, "
            f"skeleton={len(skeleton_headings)} headings, "
            f"context={len(context_chunks)} chunks"
        )

        # Transform base article
        article_output = transform_article(
            base_markdown=base["markdown"],
            brief=base["brief"],
            brand_name=base["brand_name"],
            variation_index=variation_index,
            skeleton_headings=skeleton_headings,
            context_chunks=context_chunks,
            forbidden_titles=forbidden_titles,
            cta_block=cta_block,
        )

        # SEO scoring
        seo_result = score_seo(
            article_output["markdown"],
            base["brief"]["primary_keyword"],
        )

        # Fase 3: QA Gate + Simpan — pembanding = seluruh artikel segrup
        # (riwayat lintas-batch + base + variasi sebelumnya), bukan hanya base
        article_id = _score_and_save_article(
            article_output=article_output,
            seo_result=seo_result,
            keyword=base["brief"]["primary_keyword"],
            brand_name=base["brand_name"],
            content_type=base["brief"].get("search_intent", "informational"),
            item_id=item_id,
            sibling_markdowns=sibling_markdowns or [base["markdown"]],
        )
        logger.info(
            f"[item {item_id}] Transform berhasil — article_id: {article_id}, "
            f"variation={variation_index}"
        )

        return article_output["markdown"]

    except Exception as err:
        logger.exception(
            f"[item {item_id}] Transform gagal (variation={variation_index}): {err}"
        )
        return None


# ─── Fase 3: QA Gate + Save Helper (D4 fix: deduplikasi save block) ──────────

def _fetch_prior_sibling_markdowns(
    keyword: str,
    brand: str,
    limit: int = MAX_PRIOR_SIBLINGS,
) -> list[str]:
    """
    Ambil artikel riwayat segrup brand+keyword sebagai pembanding lintas-batch.

    Artikel dari batch sebelumnya (pending/approved/needs_review) ikut jadi
    pembanding QA gate agar batch baru tidak menghasilkan konten yang kembar
    dengan artikel yang sudah pernah dibuat. Artikel rejected diabaikan.

    Returns:
        List markdown artikel lama (terbaru dulu), kosong jika tidak ada
        atau query gagal — kegagalan cek riwayat tidak boleh mematikan batch.
    """
    try:
        response = (
            supabase.table("draft_articles")
            .select("draft_content")
            .eq("keyword", keyword)
            .eq("brand", brand)
            .in_("status", ["pending", "approved", "needs_review"])
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return [
            row["draft_content"]
            for row in (response.data or [])
            if (row.get("draft_content") or "").strip()
        ]
    except Exception as err:
        logger.warning(
            f"Gagal fetch artikel riwayat untuk keyword='{keyword}', "
            f"brand='{brand}': {err}. Lanjut tanpa pembanding riwayat."
        )
        return []


def _score_and_save_article(
    article_output: dict,
    seo_result: dict,
    keyword: str,
    brand_name: str,
    content_type: str,
    item_id: str,
    sibling_markdowns: list[str],
) -> str:
    """
    Evaluasi QA gate lalu simpan artikel ke database.

    Alur:
    - Cosine > COSINE_REJECT → needs_review (tanpa retry karena retry sudah
      di-handle di transform_article level).
    - Density/judul bermasalah → langsung needs_review.
    - Semua lolos → status 'pending'.

    Args:
        article_output: Dict {"markdown": ..., "html": ...}.
        seo_result:     Hasil score_seo().
        keyword:        Primary keyword.
        brand_name:     Nama brand.
        content_type:   Search intent / content type.
        item_id:        ID item batch (untuk mark_item_success).
        sibling_markdowns: Markdown artikel saudara segrup.

    Returns:
        article_id dari database.
    """
    # Evaluasi QA gate
    qa_result = evaluate_article_quality(
        markdown=article_output["markdown"],
        sibling_markdowns=sibling_markdowns,
        keyword=keyword,
    )

    # Artikel terpotong kehabisan token (dideteksi di generator/transform,
    # SEBELUM CTA ditempel) → wajib direview manusia
    if article_output.get("truncated"):
        qa_result["pass"] = False
        qa_result["flags"].append(
            "truncated_content: artikel berakhir tanpa kalimat utuh "
            "(indikasi kehabisan token sebelum penutup)"
        )

    # Tentukan status berdasarkan QA result
    status = "pending"
    if not qa_result["pass"]:
        status = "needs_review"
        logger.warning(
            f"[item {item_id}] QA gate flagged — status=needs_review, "
            f"flags={qa_result['flags']}"
        )

    # Simpan ke database
    article_response = (
        supabase.table("draft_articles")
        .insert({
            "keyword": keyword,
            "brand": brand_name,
            "content_type": content_type,
            "draft_content": article_output["markdown"],
            "content_html": article_output["html"],
            "seo_checklist": seo_result,
            "status": status,
        })
        .execute()
    )

    article_id = article_response.data[0]["id"]
    batch_store.mark_item_success(item_id, article_id)

    # Log QA scores
    logger.info(
        f"[item {item_id}] Saved article_id={article_id}, status={status}, "
        f"qa_cosine={qa_result['max_cosine']:.3f}, "
        f"qa_kw_count={qa_result['keyword_count']}, "
        f"qa_density={qa_result['keyword_density_pct']:.2f}%, "
        f"qa_title_jaccard={qa_result['max_title_jaccard']:.2f}"
    )

    return article_id
