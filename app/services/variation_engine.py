"""
Scalable Variation Engine — Three-Layer Article Diversification

Modul ini berisi seluruh logika variasi artikel yang bekerja lintas domain
dan brand tanpa hardcoded domain-specific terms.

Tiga layer diversifikasi:
1. Structural Template Variation: heading skeleton berbeda per variasi
   (dipilih dari heading pool brand sendiri via reference_structures).
2. RAG Context Diversification: setiap variasi melihat subset chunk
   referensi berbeda (semantic offset + deterministic rotation).
3. Two-Phase Generate + Transform: variasi 1 = base article (pipeline penuh);
   variasi 2+ = transformasi base ke angle baru.
"""

import json
import logging
import re

from app.core.llm_client import generate_llm_completion
from app.core.supabase_client import supabase
from app.services.html_exporter import convert_markdown_to_html
from app.services.markdown_linter import lint_markdown
from app.services.article_generator import _normalize_heading
from app.services.rag_retriever import retrieve_all_chunks, retrieve_context, _CTA_FILTER_REGEX
from app.services.qa_gate import (
    TITLE_JACCARD_MAX,
    extract_h1,
    is_tail_truncated,
    word_jaccard,
)
from app.services.variation_profiles import get_transform_profile

logger = logging.getLogger("variation_engine")

# Jatah token output transform. 4096 terbukti membuat artikel terpotong
# sebelum sempat menulis penutup (angle teknis menghasilkan output panjang).
TRANSFORM_MAX_TOKENS = 8192


# ─── Layer 1: Structural Template Variation ───────────────────────────────────

def fetch_heading_pool(brand: str) -> list[str]:
    """
    Kumpulkan SEMUA heading unik dari reference_structures brand.

    Dedup menggunakan _normalize_heading, tapi mempertahankan teks asli
    (bentuk pertama yang ditemukan) agar skeleton tetap natural.

    Returns:
        List heading unik dalam urutan kemunculan pertama.
    """
    try:
        response = (
            supabase.table("reference_structures")
            .select("headings")
            .eq("brand", brand)
            .execute()
        )
    except Exception as err:
        logger.warning(f"Gagal fetch heading pool untuk '{brand}': {err}")
        return []

    if not response.data:
        return []

    seen_normalized: set[str] = set()
    pool: list[str] = []

    for row in response.data:
        headings = row.get("headings") or []
        for h in headings:
            h_clean = h.strip()
            if not h_clean:
                continue
            norm = _normalize_heading(h_clean)
            if norm not in seen_normalized:
                seen_normalized.add(norm)
                pool.append(h_clean)

    logger.info(
        f"Heading pool untuk brand '{brand}': {len(pool)} heading unik")
    return pool


# ─── Skeleton Plan Cache ──────────────────────────────────────────────────────

_skeleton_plan_cache: dict[str, dict[int, list[str]]] = {}


def clear_skeleton_cache() -> None:
    """Bersihkan cache skeleton plan (dipanggil di awal setiap batch job)."""
    _skeleton_plan_cache.clear()
    logger.debug("Skeleton plan cache cleared")


def plan_variation_skeletons(
    brand: str,
    keyword: str,
    variation_indices: list[int],
    base_skeleton: list[str] | None = None,
) -> dict[int, list[str]]:
    """
    Rencanakan skeleton heading untuk semua variasi sekaligus (1 LLM call).

    Hasil di-cache per brand:keyword. Degradasi bertahap berdasarkan pool size:
    - Pool >= 12: Full variation (subset bebas, min 2 heading beda)
    - Pool 7-11:  Partial (maks 2 heading diganti + urutan tengah boleh diubah)
    - Pool < 7:   Skip structural variation (semua pakai skeleton dasar)

    Args:
        brand:              Nama brand.
        keyword:            Keyword SEO.
        variation_indices:  List indeks variasi yang butuh skeleton (2, 3, ...).
        base_skeleton:      Skeleton dasar (dari article_generator). Jika None,
                            akan di-infer dari heading pool.

    Returns:
        Dict mapping variation_index -> list heading skeleton.
    """
    cache_key = f"{brand}:{keyword}"
    cached_plan = _skeleton_plan_cache.get(cache_key)

    # Fix #4: Cek keberadaan cache DAN kelengkapan semua variation_indices yang diminta
    if cached_plan and all(vi in cached_plan for vi in variation_indices):
        logger.info(f"Skeleton plan loaded from cache: {cache_key}")
        return cached_plan

    pool = fetch_heading_pool(brand)
    pool_size = len(pool)

    # Fallback: jika base_skeleton tidak diberikan, pakai pool langsung
    if not base_skeleton:
        base_skeleton = pool[:8] if pool else [
            "Pendahuluan", "Pembahasan Utama", "Kesimpulan"]

    result: dict[int, list[str]] = {}

    # ─── Degradasi & Dynamic Expansion: pool terlalu kecil (< 7 heading) ───
    if pool_size < 7:
        logger.info(
            f"Brand '{brand}' hanya punya {pool_size} heading di DB. "
            f"Menggunakan Angle-Driven Dynamic Heading Expansion untuk variasi."
        )

        # Bangun deskripsi variasi & angle per indeks
        var_descriptions = []
        for vi in variation_indices:
            prof = get_transform_profile(vi)
            label = prof.get("label", "")
            first_line = prof.get("angle", "").split("\n")[0]
            var_descriptions.append(f"- Variasi {vi} ({label}): {first_line}")
        var_desc_block = "\n".join(var_descriptions)
        base_display = "\n".join(f"  - {h}" for h in base_skeleton)

        system_prompt = (
            "Kamu adalah content structure planner. Data heading referensi brand ini terbatas.\n"
            "Tugasmu: Buatkan skeleton H2 BARU yang unik untuk setiap variasi artikel "
            "berdasarkan SKELETON DASAR dan ANGLE masing-masing variasi.\n\n"
            "ATURAN:\n"
            "- Heading PERTAMA (Pendahuluan) dan TERAKHIR (Kesimpulan/Penutup) dari skeleton dasar WAJIB dipertahankan.\n"
            "- Heading TENGAH harus DITULIS ULANG/DIREDAKSI agar mencerminkan angle variasi tersebut:\n"
            "  * Angle praktis-tips: gunakan kata aksi, cara, tips, panduan perbaikan.\n"
            "  * Angle analisis-teknis: gunakan kata spesifikasi, analisis komponen, parameter, mekanisme.\n"
            "  * Angle perbandingan: gunakan kata perbandingan, sebelum vs sesudah, studi kasus.\n"
            "  * Angle masalah-kesalahan: gunakan kata gejala, kesalahan umum, penyebab kerusakan, dampak.\n"
            "  * Angle pemula: gunakan kata dasar, pengertian, analogi, panduan awal.\n"
            "- Setiap variasi HARUS memiliki judul H2 yang BERBEDA dari variasi lain.\n"
            "- Jumlah heading per variasi: 4-6 H2.\n\n"
            "Balas HANYA dalam format JSON (tanpa markdown code block):\n"
            "{\n"
            '  "2": ["Heading A", "Heading B", ...],\n'
            '  "3": ["Heading X", "Heading Y", ...]\n'
            "}"
        )

        user_prompt = (
            f"KEYWORD: {keyword}\n\n"
            f"SKELETON DASAR (variasi 1):\n{base_display}\n\n"
            f"DESKRIPSI & ANGLE UNTUK SETIAP VARIASI:\n{var_desc_block}\n\n"
            f"Buatkan skeleton heading H2 yang unik dan selaras angle untuk setiap variasi di atas."
        )

        try:
            raw = generate_llm_completion(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.6,
                max_tokens=1500,
            )
            raw = re.sub(r"^```(?:json)?|```$", "", raw,
                         flags=re.MULTILINE).strip()
            plan = json.loads(raw)

            for vi in variation_indices:
                vi_key = str(vi)
                if vi_key in plan and isinstance(plan[vi_key], list) and len(plan[vi_key]) >= 3:
                    result[vi] = [h.strip() for h in plan[vi_key] if h.strip()]
                else:
                    result[vi] = list(base_skeleton)

            logger.info(
                f"Dynamic angle heading expansion generated for {len(result)} variations")
        except Exception as err:
            logger.warning(
                f"Gagal generate dynamic heading expansion: {err}. Fallback ke skeleton dasar.")
            for vi in variation_indices:
                result[vi] = list(base_skeleton)

        _skeleton_plan_cache[cache_key] = result
        return result

    # ─── Tentukan mode variasi ────────────────────────────────────────────
    if pool_size >= 12:
        mode = "full"
        mode_instruction = (
            "MODE: FULL VARIATION.\n"
            "Setiap variasi boleh menggunakan subset heading BERBEDA dari pool.\n"
            "ATURAN:\n"
            "- Minimal 2 heading HARUS BERBEDA dari skeleton dasar DAN dari variasi lain.\n"
            "- Heading PERTAMA dan TERAKHIR dari skeleton dasar WAJIB dipertahankan.\n"
            "- Setiap skeleton harus punya minimal 4 heading dan maksimal 8 heading.\n"
            "- Heading yang dipilih HARUS PERSIS ada di pool (tidak boleh dimodifikasi).\n"
            "- Pilih heading yang paling MENDUKUNG angle masing-masing variasi dan relevan dengan keyword."
        )
    else:
        mode = "partial"
        mode_instruction = (
            "MODE: PARTIAL VARIATION.\n"
            "Setiap variasi boleh mengganti MAKSIMAL 2 heading dari skeleton dasar "
            "dengan heading lain dari pool, dan boleh mengubah urutan heading tengah.\n"
            "ATURAN:\n"
            "- Heading PERTAMA dan TERAKHIR dari skeleton dasar WAJIB dipertahankan.\n"
            "- Setiap skeleton harus punya minimal 4 heading dan maksimal 8 heading.\n"
            "- Heading yang dipilih HARUS PERSIS ada di pool (tidak boleh dimodifikasi).\n"
            "- Pilih heading yang paling MENDUKUNG angle masing-masing variasi dan relevan dengan keyword."
        )

    logger.info(
        f"Planning skeletons — brand='{brand}', keyword='{keyword}', "
        f"mode={mode}, pool_size={pool_size}, "
        f"variations={variation_indices}"
    )

    # Fix #1: Bangun deskripsi variasi & angle per indeks
    var_descriptions = []
    for vi in variation_indices:
        prof = get_transform_profile(vi)
        label = prof.get("label", "")
        first_line = prof.get("angle", "").split("\n")[0]
        var_descriptions.append(f"- Variasi {vi} ({label}): {first_line}")
    var_desc_block = "\n".join(var_descriptions)

    # ─── LLM Call: plan semua skeleton sekaligus ──────────────────────────
    pool_display = "\n".join(f"  - {h}" for h in pool)
    base_display = "\n".join(f"  - {h}" for h in base_skeleton)

    system_prompt = (
        "Kamu adalah content structure planner. Tugasmu memilih heading "
        "untuk variasi artikel dari heading pool yang tersedia.\n\n"
        f"{mode_instruction}\n\n"
        "Balas HANYA dalam format JSON (tanpa markdown code block), "
        "dengan struktur:\n"
        "{\n"
        '  "2": ["Heading A", "Heading B", "Heading C", ...],\n'
        '  "3": ["Heading X", "Heading Y", "Heading Z", ...]\n'
        "}\n"
        "Key = variation_index (string), value = list heading dalam urutan tampil."
    )

    user_prompt = (
        f"KEYWORD: {keyword}\n\n"
        f"SKELETON DASAR (variasi 1):\n{base_display}\n\n"
        f"HEADING POOL TERSEDIA:\n{pool_display}\n\n"
        f"DESKRIPSI & ANGLE UNTUK SETIAP VARIASI:\n{var_desc_block}\n\n"
        f"Buatkan skeleton heading yang paling sesuai untuk variasi-variasi di atas."
    )

    try:
        raw = generate_llm_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.4,
            max_tokens=1500,
        )
        # Strip markdown code block jika LLM membungkusnya
        raw = re.sub(r"^```(?:json)?|```$", "", raw,
                     flags=re.MULTILINE).strip()
        plan = json.loads(raw)
    except Exception as err:
        logger.warning(
            f"Gagal parse skeleton plan untuk '{cache_key}': {err}. "
            f"Fallback semua variasi ke skeleton dasar."
        )
        for vi in variation_indices:
            result[vi] = list(base_skeleton)
        _skeleton_plan_cache[cache_key] = result
        return result

    # ─── Validasi hasil LLM ───────────────────────────────────────────────
    # Fix #2: Mapping validasi dari pool ∪ base_skeleton
    # base_skeleton didaftarkan dulu, lalu di-update pool (pool menang jika key sama)
    pool_normalized = {_normalize_heading(h): h for h in (base_skeleton or [])}
    pool_normalized.update({_normalize_heading(h): h for h in pool})

    for vi in variation_indices:
        vi_key = str(vi)
        if vi_key not in plan or not isinstance(plan[vi_key], list):
            logger.warning(
                f"Skeleton plan missing/invalid for variation {vi}. "
                f"Fallback ke skeleton dasar."
            )
            result[vi] = list(base_skeleton)
            continue

        proposed = plan[vi_key]
        validated: list[str] = []

        for h in proposed:
            h_clean = h.strip()
            norm = _normalize_heading(h_clean)
            if norm in pool_normalized:
                # Gunakan teks asli dari pool/base_skeleton untuk konsistensi
                validated.append(pool_normalized[norm])
            else:
                logger.debug(
                    f"Heading '{h_clean}' tidak ada di pool/base_skeleton brand '{brand}', dibuang."
                )

        # Validasi: heading pertama & terakhir skeleton dasar dipertahankan
        if len(base_skeleton) >= 2:
            base_first_norm = _normalize_heading(base_skeleton[0])
            base_last_norm = _normalize_heading(base_skeleton[-1])

            # Pastikan heading pertama ada dan di posisi pertama
            if not validated or _normalize_heading(validated[0]) != base_first_norm:
                validated = [base_skeleton[0]] + [
                    h for h in validated
                    if _normalize_heading(h) != base_first_norm
                ]

            # Pastikan heading terakhir ada dan di posisi terakhir
            validated_without_last = [
                h for h in validated
                if _normalize_heading(h) != base_last_norm
            ]
            validated = validated_without_last + [base_skeleton[-1]]

        # Minimum 4 heading valid
        if len(validated) < 4:
            logger.warning(
                f"Skeleton variation {vi} hanya {len(validated)} heading valid "
                f"(min 4). Fallback ke skeleton dasar."
            )
            result[vi] = list(base_skeleton)
        else:
            result[vi] = validated

    _skeleton_plan_cache[cache_key] = result
    logger.info(
        f"Skeleton plan completed for '{cache_key}': "
        f"{len(result)} variations planned"
    )
    return result


# ─── Layer 2: RAG Context Diversification ─────────────────────────────────────

def get_context_for_variation(
    keyword: str,
    brand: str,
    variation_index: int,
    max_chunks: int = 3,
) -> list[str]:
    """
    Ambil subset chunk referensi berbeda per variasi.

    Strategi:
    - Total chunks <= max_chunks: langsung return all_chunks (tanpa RPC).
    - Variasi 1: semantic top-k (dengan fallback ke all_chunks jika RPC gagal).
    - Total chunks < 3 * max_chunks: rotasi offset deterministik.
    - Total chunks >= 3 * max_chunks: semantic top-(3*max_chunks) lalu slice offset.

    Args:
        keyword:         Keyword SEO.
        brand:           Nama brand.
        variation_index: Indeks variasi (1-based).
        max_chunks:      Jumlah chunk per variasi.

    Returns:
        List string chunk referensi.
    """
    # Fix #5: Pakai retrieve_all_chunks dari rag_retriever
    all_chunks = retrieve_all_chunks(brand)
    total = len(all_chunks)

    if total == 0:
        return []

    # Fix #3: Jika total chunk <= max_chunks, kirim semua langsung tanpa RPC
    if total <= max_chunks:
        return all_chunks

    # Variasi 1: standard semantic top-k (dengan fallback ke all_chunks jika RPC rilis list kosong)
    if variation_index <= 1:
        semantic_chunks = retrieve_context(
            primary_keyword=keyword,
            brand=brand,
            top_k=max_chunks,
        )
        return semantic_chunks if semantic_chunks else all_chunks[:max_chunks]

    # Rotasi deterministik untuk brand dengan data minim (< 3 * max_chunks)
    threshold = 3 * max_chunks
    if total < threshold:
        offset = ((variation_index - 1) * max_chunks) % total
        rotated = all_chunks[offset:] + all_chunks[:offset]
        return rotated[:max_chunks]

    # Semantic top-(3*max_chunks) lalu slice per variasi
    expanded = retrieve_context(
        primary_keyword=keyword,
        brand=brand,
        top_k=threshold,
    )
    if not expanded:
        expanded = all_chunks[:threshold]

    offset = ((variation_index - 1) * max_chunks) % len(expanded)
    sliced = expanded[offset:offset + max_chunks]

    # Jika slice melewati batas, wrap around
    if len(sliced) < max_chunks:
        sliced += expanded[:max_chunks - len(sliced)]

    return sliced


# ─── Layer 3: Two-Phase Transform ─────────────────────────────────────────────

def transform_article(
    base_markdown: str,
    brief: dict,
    brand_name: str,
    variation_index: int,
    skeleton_headings: list[str],
    context_chunks: list[str],
    forbidden_titles: list[str] | None = None,
) -> dict:
    """
    Phase 2 Transform: Mengubah base article ke angle baru.

    Preservasi:
    - H1 baru WAJIB mengandung primary keyword tapi BERBEDA dari judul asli.
    - Primary keyword persis 3-5x.
    - Info kontak/CTA dari artikel asli dipertahankan di paragraf terakhir.
    - Fakta inti boleh diambil tapi DILARANG menyalin kalimat verbatim.

    Args:
        base_markdown:     Markdown artikel base (variasi 1).
        brief:             Brief keyword (dari keyword_brief).
        brand_name:        Nama brand.
        variation_index:   Indeks variasi (2+).
        skeleton_headings: Heading skeleton untuk variasi ini.
        context_chunks:    Chunk referensi hasil diversifikasi.
        forbidden_titles:  H1 dari artikel lain di grup brand+keyword
                           yang harus dihindari (Fase 2 uniqueness).

    Returns:
        Dict {"markdown": ..., "html": ...}
    """
    forbidden_titles = forbidden_titles or []
    profile = get_transform_profile(variation_index)
    primary_keyword = brief.get("primary_keyword", "")
    search_intent = brief.get("search_intent", "informational")

    # Condense context chunks (max 3 × 400 char)
    condensed = []
    for chunk in context_chunks[:3]:
        if len(chunk) > 400:
            condensed.append(chunk[:400] + "...")
        else:
            condensed.append(chunk)
    context_block = "\n---\n".join(
        condensed) if condensed else "(tidak ada konteks tambahan)"

    # Build skeleton display
    skeleton_display = "\n".join(f"## {h}" for h in skeleton_headings)

    # Extract CTA dari base article (paragraf terakhir)
    cta_block = _extract_cta_from_markdown(base_markdown)

    # Fase 2: Build forbidden titles block for prompt
    title_modifier_hint = profile.get("title_modifier_hint", "")
    forbidden_block = ""
    if forbidden_titles:
        forbidden_list = "\n".join(f"  - \"{t}\"" for t in forbidden_titles)
        forbidden_block = (
            f"\n═══ JUDUL YANG SUDAH ADA (DILARANG MENYERUPAI) ═══\n"
            f"{forbidden_list}\n"
            f"Judul H1 baru HARUS BERBEDA secara signifikan dari semua judul di atas.\n"
        )
    modifier_hint_block = ""
    if title_modifier_hint:
        modifier_hint_block = (
            f"\n═══ POLA JUDUL YANG DIREKOMENDASIKAN ═══\n"
            f"Gunakan pola modifier: \"{title_modifier_hint}\" + keyword.\n"
        )

    system_prompt = f"""Kamu adalah penulis konten SEO profesional untuk brand {brand_name}.
Tugasmu: TRANSFORMASI artikel base di bawah menjadi artikel BARU dengan angle berbeda.

═══ ANGLE PENULISAN (WAJIB DIIKUTI) ═══
{profile['angle']}

═══ STRUKTUR HEADING (Gunakan heading di bawah sebagai acuan. Kamu BOLEH meredaksi/menyesuaikan kata pada H2 agar selaras dengan angle penulisan artikel ini) ═══
{skeleton_display}

═══ ATURAN PRESERVASI ═══
1. H1 (judul) BARU wajib mengandung keyword "{primary_keyword}" PERSIS, tapi HARUS BERBEDA dari judul artikel asli.
2. Setiap H2 WAJIB mengekspresikan angle penulisan ini (misal: angle tips -> H2 kata aksi/tips; angle masalah -> H2 gejala/kesalahan; angle teknis -> H2 analisis/spesifikasi).
3. Keyword "{primary_keyword}" harus muncul MAKSIMAL 5 kali di seluruh artikel (termasuk H1). JANGAN melebihi 5 kali.
4. Jika artikel asli punya paragraf CTA/info kontak di akhir: SALIN PERSIS kata per kata sebagai paragraf terakhir artikel baru. DILARANG memparafrase, meringkas, atau mengubah satu kata pun pada paragraf CTA.
5. Fakta inti dari artikel asli BOLEH dipakai, tapi DILARANG menyalin kalimat verbatim — harus ditulis ulang dengan struktur kalimat baru yang segar. KECUALI paragraf CTA/info kontak (lihat aturan 4): itu satu-satunya bagian yang WAJIB disalin persis.
6. Panjang artikel: 800-1200 kata.
{forbidden_block}{modifier_hint_block}
═══ ATURAN FORMAT ═══
- DILARANG menggunakan tabel (Markdown table / HTML table).
- Bullet points HANYA pada section yang memang butuh list (gejala/langkah/persyaratan).
- Gunakan bold SECUKUPNYA (maksimal 2-3 frasa penting per section). DILARANG list bertingkat lebih dari 1 level — format boros seperti itu membuat artikel kepanjangan dan terpotong.
- DILARANG mengulang kalimat/frasa yang sudah ditulis di section sebelumnya.
- Tulis dalam Bahasa Indonesia yang natural dan informatif.
- Output: Markdown murni dimulai dengan # (H1).

═══ KONTEKS REFERENSI TAMBAHAN (sumber informasi baru) ═══
{context_block}

{f'═══ CTA/INFO KONTAK ASLI (SALIN VERBATIM sebagai paragraf terakhir — jangan ubah satu kata pun) ═══{chr(10)}{cta_block}' if cta_block else ''}"""

    user_prompt = (
        f"KEYWORD UTAMA: {primary_keyword}\n"
        f"SEARCH INTENT: {search_intent}\n\n"
        f"ARTIKEL BASE UNTUK DITRANSFORMASI:\n\n{base_markdown}"
    )

    logger.info(
        f"Transform — keyword='{primary_keyword}', variation={variation_index}, "
        f"profile='{profile['label']}', temperature={profile['temperature']}, "
        f"forbidden_titles={len(forbidden_titles)}"
    )

    raw_output = generate_llm_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=profile["temperature"],
        max_tokens=TRANSFORM_MAX_TOKENS,
    )

    # Clean output: pastikan dimulai dengan heading
    markdown_output = _clean_markdown_output(raw_output)

    # Fase 1: Structural linter — fix heading duplikat/lompatan sebelum HTML
    markdown_output = lint_markdown(markdown_output)

    # Fase 2: Validasi H1 — word-jaccard terhadap forbidden_titles
    if forbidden_titles:
        result_h1 = extract_h1(markdown_output)
        if result_h1 and _is_title_too_similar(result_h1, forbidden_titles):
            logger.warning(
                f"H1 terlalu mirip forbidden_titles, retry 1x: '{result_h1[:60]}'"
            )
            # Retry dengan instruksi judul lebih tegas
            retry_user_prompt = (
                f"KEYWORD UTAMA: {primary_keyword}\n"
                f"SEARCH INTENT: {search_intent}\n\n"
                f"PERINGATAN: Judul H1 HARUS BENAR-BENAR BERBEDA dari judul berikut:\n"
                + "\n".join(f"- \"{t}\"" for t in forbidden_titles)
                + f"\n\nGunakan pola modifier: \"{title_modifier_hint}\" + keyword untuk membentuk judul yang unik.\n\n"
                f"ARTIKEL BASE UNTUK DITRANSFORMASI:\n\n{base_markdown}"
            )
            retry_output = generate_llm_completion(
                system_prompt=system_prompt,
                user_prompt=retry_user_prompt,
                temperature=min(profile["temperature"] + 0.1, 1.0),
                max_tokens=TRANSFORM_MAX_TOKENS,
            )
            retry_md = lint_markdown(_clean_markdown_output(retry_output))
            retry_h1 = extract_h1(retry_md)
            if retry_h1 and not _is_title_too_similar(retry_h1, forbidden_titles):
                markdown_output = retry_md
                logger.info(f"Retry berhasil, H1 baru: '{retry_h1[:60]}'")
            else:
                logger.warning(
                    "Retry gagal, H1 masih mirip. Lanjut dengan output pertama."
                )

    # Deteksi truncation SEBELUM CTA ditempel — CTA tempelan akan membuat
    # ekor artikel terlihat utuh padahal body-nya buntung
    truncated = is_tail_truncated(markdown_output)
    if truncated:
        logger.warning(
            f"Output transform terindikasi terpotong (variation={variation_index})"
        )

    # Jaminan CTA verbatim (kode, bukan prompt): berapa kali pun artikel
    # ditulis ulang oleh LLM/retry, paragraf CTA selalu identik dengan base
    markdown_output = _enforce_cta_verbatim(markdown_output, cta_block)

    html_output = convert_markdown_to_html(markdown_output)

    return {
        "markdown": markdown_output,
        "html": html_output,
        "truncated": truncated,
    }


def _extract_cta_from_markdown(markdown_text: str) -> str:
    """
    Ekstrak blok CTA/info kontak dari akhir artikel markdown.

    Mengambil rangkaian paragraf CTA yang bersebelahan (bukan hanya satu
    paragraf) agar CTA multi-paragraf — mis. ajakan + baris kontak — terbawa
    utuh. Deteksi memakai _CTA_FILTER_REGEX dari rag_retriever (D2 fix)
    ditambah pola nomor kontak/link chat (_CTA_CONTACT_REGEX).
    """
    paragraphs = [p.strip() for p in markdown_text.split("\n\n") if p.strip()]
    cta_run = _find_cta_run(paragraphs)
    if cta_run is None:
        return ""

    start_idx, end_idx = cta_run
    return "\n\n".join(paragraphs[start_idx:end_idx + 1])


# Pola nomor kontak/link chat yang menandakan paragraf CTA meskipun tidak ada
# kata kunci ajakan (mis. baris berisi nomor WhatsApp saja).
_CTA_CONTACT_REGEX = re.compile(
    r"(\+62[\s\-.]?\d|08\d{2}[\s\-.]?\d|wa\.me/|api\.whatsapp\.com|t\.me/)",
    re.IGNORECASE,
)


def _is_cta_paragraph(paragraph: str) -> bool:
    """Cek apakah sebuah paragraf non-heading mengandung indikasi CTA/kontak."""
    if paragraph.startswith("#"):
        return False
    return bool(
        _CTA_FILTER_REGEX.search(paragraph)
        or _CTA_CONTACT_REGEX.search(paragraph)
    )


def _find_cta_run(paragraphs: list[str]) -> tuple[int, int] | None:
    """
    Cari rangkaian paragraf CTA bersebelahan yang paling dekat dengan akhir.

    Returns:
        Tuple (start_idx, end_idx) inklusif, atau None jika tidak ada
        paragraf CTA sama sekali.
    """
    last_match = None
    for idx in range(len(paragraphs) - 1, -1, -1):
        if _is_cta_paragraph(paragraphs[idx]):
            last_match = idx
            break

    if last_match is None:
        return None

    # Perluas ke atas selama paragraf sebelumnya juga paragraf CTA
    start_idx = last_match
    while start_idx > 0 and _is_cta_paragraph(paragraphs[start_idx - 1]):
        start_idx -= 1

    return start_idx, last_match


def _enforce_cta_verbatim(markdown_text: str, cta_block: str) -> str:
    """
    Jaminan deterministik: paragraf CTA di output transform diganti dengan
    CTA asli dari artikel base, karakter per karakter.

    Prompt hanya MENGARAHKAN LLM menyalin CTA; fungsi ini yang MENJAMIN.
    Jika LLM memparafrase CTA → diganti verbatim. Jika LLM menghilangkan
    CTA → ditempel di akhir artikel.
    """
    if not cta_block:
        return markdown_text

    paragraphs = [p.strip() for p in markdown_text.split("\n\n") if p.strip()]
    cta_run = _find_cta_run(paragraphs)

    if cta_run is not None:
        start_idx, end_idx = cta_run
        current_cta = "\n\n".join(paragraphs[start_idx:end_idx + 1])
        if current_cta == cta_block:
            return markdown_text  # Sudah verbatim, tidak perlu diubah

        paragraphs = (
            paragraphs[:start_idx] + [cta_block] + paragraphs[end_idx + 1:]
        )
        logger.info(
            "CTA output transform berbeda dari base — diganti verbatim oleh kode"
        )
    else:
        paragraphs.append(cta_block)
        logger.warning(
            "CTA hilang di output transform — CTA base ditempel di akhir artikel"
        )

    return "\n\n".join(paragraphs)


def _clean_markdown_output(raw: str) -> str:
    """Bersihkan output LLM: strip code block wrapper, pastikan dimulai #."""
    cleaned = re.sub(r"^```(?:markdown)?|```$", "",
                     raw, flags=re.MULTILINE).strip()

    # Jika output tidak dimulai dengan heading, cari heading pertama
    if not cleaned.startswith("#"):
        match = re.search(r"^(# .+)", cleaned, re.MULTILINE)
        if match:
            cleaned = cleaned[match.start():]

    return cleaned


# ─── Fase 2: H1 Uniqueness Helper ────────────────────────────────────────────
# extract_h1, word_jaccard, dan TITLE_JACCARD_MAX di-import dari qa_gate
# sebagai satu sumber (A6) — tidak ada definisi duplikat di sini.


def _is_title_too_similar(
    title: str,
    forbidden_titles: list[str],
    threshold: float = TITLE_JACCARD_MAX,
) -> bool:
    """
    Cek apakah title terlalu mirip dengan salah satu forbidden_titles.

    Returns:
        True jika word-jaccard > threshold terhadap salah satu judul.
    """
    for ft in forbidden_titles:
        sim = word_jaccard(title, ft)
        if sim > threshold:
            logger.debug(
                f"Title jaccard {sim:.2f} > {threshold}: "
                f"'{title[:40]}' vs '{ft[:40]}'"
            )
            return True
    return False
