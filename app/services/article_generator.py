import logging
import math
import re
from collections import Counter
from app.core.supabase_client import supabase
from app.core.llm_client import generate_llm_completion
from app.services.html_exporter import convert_markdown_to_html
from app.services.markdown_linter import lint_markdown, strip_markdown_tables
from app.services.qa_gate import is_tail_truncated
from app.services.rag_retriever import _CTA_FILTER_REGEX
from app.services.variation_profiles import get_variation_config as _get_variation_config

logger = logging.getLogger("article_generator")

# ─── Konstanta Skeleton ────────────────────────────────────────────────────────

# Jatah token output artikel. 4096 terbukti membuat artikel base yang panjang
# terpotong di tengah kalimat sebelum sempat menulis penutup/CTA.
GENERATION_MAX_TOKENS = 8192

# Jumlah minimum artikel referensi yang dibutuhkan agar pola mayoritas heading bisa dihitung.
# Jika kurang dari ini, heading dari semua referensi yang ada akan digabungkan apa adanya.
MIN_ARTICLES_FOR_MAJORITY_VOTING = 3

# Skeleton fallback jika brand belum punya referensi sama sekali di database
FALLBACK_SKELETON = ["Pendahuluan", "Pembahasan Utama",
                     "Manfaat dan Keunggulan", "Kesimpulan"]

# Kata kunci penutup generik — HANYA digunakan sebagai fallback terakhir
# ketika brand belum punya data reference_structures sama sekali.
# Untuk brand yang sudah punya data, closing section dideteksi otomatis dari pola heading.
_CLOSING_KEYWORDS_FALLBACK = ("penutup", "kesimpulan",
                              "ringkasan", "closing", "conclusion")

# Threshold minimum persentase kemunculan heading di posisi terakhir
# agar dianggap sebagai closing section brand tersebut.
CLOSING_SECTION_MIN_FREQUENCY = 0.3

# Regex untuk menormalisasi numbered heading sebelum majority voting.
# "1. Menjamin Keselamatan" → "Menjamin Keselamatan"
# "2) Mencegah Risiko" → "Mencegah Risiko"
# Hanya strip prefix angka + titik/paren + spasi di awal heading.
_HEADING_NUMBER_REGEX = re.compile(r"^\d{1,2}[\.\)]\s+")

# Regex untuk menormalisasi prefix definisi/pertanyaan sebelum voting.
# "Pengertian Sertifikat..." → "Sertifikat..."
# "Apa Itu SLO Listrik?" → "SLO Listrik?"
# Memungkinkan heading semantik serupa terhitung bersama.
_HEADING_PREFIX_REGEX = re.compile(
    r"^(pengertian|apa itu|apa yang dimaksud|mengenal|mengapa|kenapa|bagaimana)\s+",
    re.IGNORECASE,
)

# Jumlah minimum heading yang diinginkan dalam skeleton.
# Jika hasil majority voting < ini, threshold akan diturunkan bertahap.
MIN_SKELETON_HEADINGS = 5

# Jumlah maksimum heading dalam skeleton agar artikel tidak terlalu terfragmentasi.
MAX_SKELETON_HEADINGS = 8

# Stop words yang diabaikan saat menghitung IDF keyword relevance.
# Kata-kata ini terlalu umum dan tidak membedakan artikel satu dengan lainnya.
_IDF_STOP_WORDS = frozenset({
    "yang", "dan", "di", "ke", "dari", "untuk", "dengan", "pada", "oleh",
    "ini", "itu", "atau", "juga", "tidak", "agar", "serta", "adalah",
    "apa", "saja", "harus", "jika", "bisa", "akan", "sudah", "belum",
    "lebih", "agar", "agar", "karena", "maka", "tetapi", "namun",
    "servis", "service", "jasa", "buat", "buat", "cara", "tips",
    "panduan", "lengkap", "mudah", "terbaik", "profesional",
})

# Rasio minimum artikel yang harus lolos filter keyword agar skeleton
# menggunakan subset artikel. Jika < rasio ini, fallback ke semua artikel.
_MIN_RELEVANT_ARTICLE_RATIO = 0.15

# Rasio threshold minimum saat adaptive threshold diturunkan (20% dari total artikel).
# Contoh: 19 artikel → minimum threshold = ceil(19 * 0.2) = 4 artikel.
MIN_VOTING_THRESHOLD_RATIO = 0.2

# ─── Konstanta Intent-Aware Layer ─────────────────────────────────────────────

# Mapping search_intent (dari brief LLM) → instruksi tambahan di system prompt.
# Memberikan arahan spesifik tentang SUDUT PENULISAN berdasarkan intent keyword,
# sementara skeleton heading tetap mengikuti pola brand.
INTENT_INSTRUCTIONS = {
    "transactional": (
        "FOKUS ARTIKEL: MENGONVERSI pembaca menjadi pelanggan.\n"
        "- Hubungkan setiap masalah dengan urgensi untuk bertindak.\n"
        "- Tekankan keunggulan layanan dan value for money.\n"
        "- Berikan transparansi (harga, proses, estimasi) untuk membangun trust.\n"
        "- Akhiri dengan ajakan bertindak yang jelas dan natural."
    ),
    "informational": (
        "FOKUS ARTIKEL: MENDEDUKASI pembaca secara menyeluruh.\n"
        "- Berikan penjelasan komprehensif dengan data, angka, dan contoh konkret.\n"
        "- Jadikan artikel ini referensi terlengkap di topik ini.\n"
        "- Gunakan bahasa yang mudah dipahami orang awam."
    ),
    "navigational": (
        "FOKUS ARTIKEL: MEMANDU pembaca menemukan informasi spesifik.\n"
        "- Sajikan informasi secara terstruktur dan mudah di-scan.\n"
        "- Gunakan list dan bold untuk poin-poin penting.\n"
        "- Pastikan pembaca menemukan jawaban dalam 30 detik pertama."
    ),
    "question": (
        "FOKUS ARTIKEL: MENJAWAB pertanyaan dengan cepat dan tepat.\n"
        "- Paragraf pertama WAJIB langsung menjawab pertanyaan inti.\n"
        "- Gunakan format yang mudah di-scan (list, bold key points).\n"
        "- Optimalkan untuk featured snippet Google.\n"
        "- Jangan bertele-tele — langsung ke inti jawaban."
    ),
}

# Mapping search_intent → tone instruction untuk system prompt.
_INTENT_TONE_MAP = {
    "transactional": "persuasif namun informatif, membangun trust dan mengarahkan ke action",
    "informational": "profesional dan informatif",
    "navigational": "ringkas, terstruktur, dan mudah dipindai",
    "question": "langsung, jelas, dan to-the-point",
}


# ─── Fungsi Publik ─────────────────────────────────────────────────────────────

def generate_article(
    brief: dict,
    context_chunks: list[str],
    brand_name: str,
    brand_context: str,
    cta_patterns: list[str] | None = None,
    variation_index: int = 0,
) -> dict:
    """
    Menghasilkan artikel SEO menggunakan metode 2-Phase Generation:

    Phase 1: Mengambil skeleton heading H2 terbaik dari reference_structures
             di database, disesuaikan dengan brand (tanpa filter content_type).
    Phase 2: Menginstruksikan LLM untuk mengisi konten di bawah setiap heading
             tanpa mengubah struktur heading yang sudah dikunci.
             Cara pengisian disesuaikan dengan search_intent dari brief.

    Args:
        brief:            Output dari keyword_brief.generate_brief()
        context_chunks:   Hasil RAG retriever (potongan teks referensi brand)
        brand_name:       Nama brand yang terdeteksi
        brand_context:    Domain context brand (gabungan teks referensi)
        cta_patterns:     List contoh CTA asli brand dari RAG (opsional)
        variation_index:  Indeks variasi artikel (0=default, 1..N untuk looping).
                          Setiap variasi mendapat angle penulisan berbeda.

    Returns:
        Dictionary berisi:
        - "markdown": Artikel dalam format Markdown murni
        - "html": Artikel dalam format Clean Semantic HTML
    """
    # Extract search_intent dari brief (hasil analisis LLM di keyword_brief)
    search_intent = brief.get("search_intent", "informational").lower().strip()

    # Diagnostic logging: track variation usage
    var_cfg = _get_variation_config(variation_index)
    logger.info(
        f"generate_article — keyword='{brief.get('primary_keyword', '')}', "
        f"variation_index={variation_index}, label='{var_cfg['label']}', "
        f"temperature={var_cfg['temperature']}, "
        f"has_angle={'yes' if var_cfg['angle'] else 'no'}"
    )

    # Phase 1: Ambil skeleton heading dari database (brand-specific, keyword-aware)
    skeleton_headings = _fetch_best_skeleton(
        brand_name,
        primary_keyword=brief.get("primary_keyword", ""),
    )

    logger.info(
        f"Skeleton fetched — {len(skeleton_headings)} headings: "
        f"{skeleton_headings[:3]}... (variation={variation_index})"
    )
    brand_has_cta, base_tone = _determine_brand_style(brand_name)

    # Tentukan CTA final dan tone berdasarkan kombinasi brand + intent
    has_cta, tone_instruction = _resolve_cta_intent(
        brand_has_cta, search_intent, base_tone)

    # Ambil judul referensi brand sebagai contoh pola H1
    reference_titles = _fetch_brand_titles(brand_name)

    # Phase 2: LLM mengisi konten di dalam skeleton (intent-aware)
    markdown_draft = _generate_with_skeleton(
        brief=brief,
        context_chunks=context_chunks,
        brand_name=brand_name,
        brand_context=brand_context,
        skeleton_headings=skeleton_headings,
        search_intent=search_intent,
        has_cta=has_cta,
        tone_instruction=tone_instruction,
        cta_patterns=cta_patterns or [],
        reference_titles=reference_titles,
        variation_index=variation_index,
    )

    # Fase 1: Structural linter — fix heading duplikat/lompatan sebelum HTML
    markdown_draft = lint_markdown(markdown_draft)

    # Strip tabel — kode menjamin, bukan prompt
    markdown_draft = strip_markdown_tables(markdown_draft)

    # Deteksi artikel terpotong kehabisan token (gejala: kalimat menggantung)
    truncated = is_tail_truncated(markdown_draft)
    if truncated:
        logger.warning(
            f"Output generate terindikasi terpotong "
            f"(keyword='{brief.get('primary_keyword', '')}')"
        )

    html_draft = convert_markdown_to_html(markdown_draft)

    return {
        "markdown": markdown_draft,
        "html": html_draft,
        "truncated": truncated,
    }


# ─── Phase 1: Skeleton & Brand Style ──────────────────────────────────────────

def _fetch_best_skeleton(
    brand_name: str,
    primary_keyword: str = "",
) -> list[str]:
    """
    Phase 1: Mengambil pola heading H2 terbaik dari tabel reference_structures.

    Menggunakan "majority voting" jika ada >= 3 artikel referensi.
    Jika primary_keyword diberikan, artikel difilter berdasarkan relevansi
    keyword (IDF-weighted) agar skeleton tidak mengandung heading off-topic.
    Heading section CTA (mis. 'Butuh Bantuan ...?') selalu ditambatkan di
    posisi terakhir — referensi dengan ekstraksi tidak lengkap bisa membuat
    heading CTA nyasar ke awal skeleton hasil merge.
    """
    headings = _query_headings(brand_name, primary_keyword)
    if headings:
        return _pin_cta_headings_last(headings)

    logger.info(
        f"Tidak ada reference_structures untuk brand '{brand_name}'. "
        f"Menggunakan skeleton fallback."
    )
    return FALLBACK_SKELETON


def _pin_cta_headings_last(headings: list[str]) -> list[str]:
    """
    Tambatkan heading section CTA/bantuan di posisi terakhir skeleton.

    Heading seperti 'Butuh Bantuan Pembuatan Visa Jepang?' adalah identitas
    struktur brand yang di artikel referensi selalu berada paling akhir.
    Hanya ambil maksimal 1 heading CTA penutup agar tidak ada H2 penutup ganda.
    """
    non_cta_headings = [h for h in headings if not _CTA_FILTER_REGEX.search(h)]
    cta_headings = [h for h in headings if _CTA_FILTER_REGEX.search(h)]

    # Batasi CTA heading maksimal 1 di akhir agar tidak ada H2 penutup ganda
    final_cta = cta_headings[:1] if cta_headings else []

    if cta_headings and non_cta_headings and headings != non_cta_headings + final_cta:
        logger.info(
            f"Heading CTA dipindahkan ke akhir skeleton: {final_cta}"
        )

    return non_cta_headings + final_cta


def _query_headings(
    brand_name: str,
    primary_keyword: str = "",
) -> list[str] | None:
    """
    Query headings dari reference_structures dan opsional filter berdasarkan
    relevansi keyword menggunakan IDF-weighted scoring.

    Jika primary_keyword kosong, semua artikel brand digunakan (perilaku lama).
    Jika primary_keyword diberikan, artikel di-score berdasarkan IDF dan
    hanya artikel relevan yang digunakan untuk voting.
    """
    try:
        response = (
            supabase.table("reference_structures")
            .select("title, headings")
            .eq("brand", brand_name)
            .execute()
        )
    except Exception as err:
        logger.warning(
            f"Gagal mengambil reference_structures untuk '{brand_name}': {err}")
        return None

    if not response.data:
        return None

    # Kumpulkan semua title + headings pairs
    articles = [
        {
            "title": row.get("title", "") or "",
            "headings": row.get("headings", []) or [],
        }
        for row in response.data
        if row.get("headings")
    ]

    if not articles:
        return None

    # Filter artikel berdasarkan relevansi keyword (jika keyword diberikan)
    if primary_keyword:
        articles = _filter_articles_by_keyword(articles, primary_keyword)

    all_heading_sets = [art["headings"] for art in articles]

    if len(all_heading_sets) < MIN_ARTICLES_FOR_MAJORITY_VOTING:
        return _merge_unique_headings(all_heading_sets)

    return _majority_vote_headings(all_heading_sets)


# ─── Keyword Relevance Filtering ─────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    """
    Tokenisasi teks menjadi list kata lowercase (alphabetic only, min 3 char).
    Stop words dan kata terlalu pendek diabaikan.
    """
    return [
        w for w in re.findall(r"[a-z]+", text.lower())
        if len(w) >= 3 and w not in _IDF_STOP_WORDS
    ]


def _filter_articles_by_keyword(
    articles: list[dict],
    primary_keyword: str,
) -> list[dict]:
    """
    Filter artikel berdasarkan relevansi keyword menggunakan IDF-weighted scoring.

    Langkah:
    1. Hitung IDF setiap kata keyword terhadap semua title artikel brand.
    2. Score setiap artikel = jumlah IDF kata keyword yang muncul di title.
    3. Filter: ambil artikel dengan score > 0.
    4. Fallback: jika terlalu sedikit artikel lolos (< 15% total), pakai semua.

    Args:
        articles:       List dict {"title": str, "headings": list[str]}.
        primary_keyword: Keyword SEO (contoh: "servis ac bmw").

    Returns:
        Subset artikel yang relevan, atau semua artikel jika fallback.
    """
    keyword_tokens = _tokenize(primary_keyword)
    if not keyword_tokens:
        return articles  # keyword hanya stop words → tidak bisa filter

    total = len(articles)

    # Hitung Document Frequency (DF): berapa artikel yang mengandung setiap kata
    df: Counter[str] = Counter()
    for art in articles:
        title_tokens = set(_tokenize(art["title"]))
        for token in keyword_tokens:
            if token in title_tokens:
                df[token] += 1

    # Hitung IDF: log(N / df) — kata yang jarang muncul mendapat bobot lebih tinggi
    idf: dict[str, float] = {
        token: math.log(total / max(freq, 1))
        for token, freq in df.items()
    }

    # Score setiap artikel: jumlah IDF kata keyword yang muncul di title
    scored: list[tuple[float, dict]] = []
    for art in articles:
        title_tokens = set(_tokenize(art["title"]))
        score = sum(
            idf[token]
            for token in keyword_tokens
            if token in title_tokens
        )
        scored.append((score, art))

    # Filter: hanya artikel dengan score > 0 (ada minimal 1 kata keyword spesifik)
    relevant = [(s, art) for s, art in scored if s > 0]

    # Fallback: jika terlalu sedikit artikel relevan, pakai semua
    min_relevant = max(
        MIN_ARTICLES_FOR_MAJORITY_VOTING,
        int(total * _MIN_RELEVANT_ARTICLE_RATIO),
    )
    if len(relevant) < min_relevant:
        logger.debug(
            f"Keyword '{primary_keyword}' hanya match {len(relevant)} artikel "
            f"(min {min_relevant}). Fallback ke semua {total} artikel."
        )
        return articles

    # Urutkan descending by score dan return artikel saja
    relevant.sort(key=lambda x: -x[0])
    return [art for _, art in relevant]


def _merge_unique_headings(heading_sets: list[list[str]]) -> list[str]:
    """Menggabungkan heading dari beberapa artikel, menjaga urutan dan keunikan."""
    seen: set[str] = set()
    merged: list[str] = []

    for headings in heading_sets:
        for heading in headings:
            normalized = _normalize_heading(heading)
            if normalized not in seen:
                seen.add(normalized)
                merged.append(heading.strip())

    return merged if merged else FALLBACK_SKELETON


def _normalize_heading(heading: str) -> str:
    """
    Normalisasi heading untuk perbandingan voting:
    1. Strip prefix angka ("1. ", "2) ") → numbered list normalization.
    2. Strip prefix definisi/pertanyaan ("Apa itu ", "Pengertian ") → semantic grouping.
    3. Strip trailing punctuation (?, !, ., :) → question/statement grouping.
    4. Lowercase.

    Contoh:
    - "1. Menjamin Keselamatan" → "menjamin keselamatan"
    - "Pengertian Sertifikat Laik Operasi (SLO)" → "sertifikat laik operasi (slo)"
    - "Apa Itu SLO Listrik?" → "slo listrik"
    - "Kesimpulan" → "kesimpulan"
    """
    stripped = _HEADING_NUMBER_REGEX.sub("", heading.strip())
    stripped = _HEADING_PREFIX_REGEX.sub("", stripped)
    stripped = stripped.rstrip("?!.:;")
    return stripped.strip().lower()


def _majority_vote_headings(heading_sets: list[list[str]]) -> list[str]:
    """
    Memilih heading yang muncul di >= 50% artikel referensi.

    Heading dinormalisasi (strip prefix angka) sebelum dihitung agar heading
    numbered list seperti "1. Menjamin Keselamatan" dan "1. Menjamin Keamanan"
    dianggap sebagai heading yang sama.

    Adaptive threshold: jika hasil 50% < MIN_SKELETON_HEADINGS, threshold
    diturunkan bertahap (step 10%) sampai minimum MIN_VOTING_THRESHOLD_RATIO.
    """
    total_articles = len(heading_sets)
    initial_threshold = total_articles / 2
    floor_threshold = max(2, int(total_articles * MIN_VOTING_THRESHOLD_RATIO))

    # Hitung frekuensi dengan normalisasi heading
    heading_counter: Counter[str] = Counter()
    heading_original: dict[str, str] = {}
    heading_positions: dict[str, list[int]] = {}

    for headings in heading_sets:
        for idx, heading in enumerate(headings):
            normalized = _normalize_heading(heading)
            heading_counter[normalized] += 1

            # Simpan heading asli yang paling sering muncul (best representative)
            if normalized not in heading_original:
                heading_original[normalized] = heading.strip()

            if normalized not in heading_positions:
                heading_positions[normalized] = []
            heading_positions[normalized].append(idx)

    # Adaptive threshold: mulai dari 50%, turunkan jika hasil terlalu sedikit
    threshold = initial_threshold
    result: list[str] = []

    while threshold >= floor_threshold:
        popular_headings = [
            key for key, count in heading_counter.items()
            if count >= threshold
        ]

        # Urutkan berdasarkan posisi rata-rata agar urutan konsisten
        popular_headings.sort(
            key=lambda h: sum(heading_positions[h]) / len(heading_positions[h])
        )

        result = [heading_original[h] for h in popular_headings]

        if len(result) >= MIN_SKELETON_HEADINGS:
            break

        # Turunkan threshold bertahap (step 10% dari total artikel)
        step = max(1, int(total_articles * 0.1))
        threshold -= step

    # Top-N fallback: jika adaptive threshold masih belum cukup,
    # ambil heading paling frequent (max MAX_SKELETON_HEADINGS)
    if len(result) < MIN_SKELETON_HEADINGS:
        closing_norm = _normalize_heading("Kesimpulan")  # default closing

        # Pisahkan closing section dari heading lainnya
        non_closing = []
        closing = []
        for h in heading_counter.keys():
            if h == closing_norm or h in _CLOSING_KEYWORDS_FALLBACK:
                closing.append(h)
            else:
                non_closing.append(h)

        # Urutkan non-closing: frequency desc, lalu avg position asc
        non_closing.sort(
            key=lambda h: (
                -heading_counter[h],
                sum(heading_positions[h]) / len(heading_positions[h]),
            ),
        )

        # Ambil top-N dan letakkan closing di akhir
        slots = MAX_SKELETON_HEADINGS - (1 if closing else 0)
        selected = non_closing[:slots]
        if closing:
            # Pilih closing dengan frequency tertinggi
            best_closing = max(closing, key=lambda h: heading_counter[h])
            selected.append(best_closing)

        result = [heading_original[h] for h in selected]

    return result if result else FALLBACK_SKELETON


def _determine_brand_style(brand_name: str) -> tuple[bool, str]:
    """
    Menentukan gaya CTA dan tone instruksi berdasarkan data brand di database.

    Query langsung semua data brand tanpa filter content_type.
    Return: (brand_has_cta, base_tone_instruction)
    """
    result = _query_brand_cta(brand_name)

    if result is None:
        return False, "profesional dan informatif"

    return result


def _query_brand_cta(brand_name: str) -> tuple[bool, str] | None:
    """Helper: query has_cta dari reference_structures, return None jika kosong."""
    try:
        response = (
            supabase.table("reference_structures")
            .select("has_cta")
            .eq("brand", brand_name)
            .limit(10)
            .execute()
        )
    except Exception as err:
        logger.warning(f"Gagal membaca gaya brand dari DB: {err}")
        return None

    if not response.data:
        return None

    # Gunakan majority: jika lebih dari 50% artikel punya CTA, maka brand ini punya CTA
    cta_count = sum(1 for row in response.data if row.get("has_cta"))
    has_cta = cta_count > len(response.data) / 2

    tone = "profesional dan informatif"
    if has_cta:
        tone = "informatif dengan ajakan bertindak (CTA) yang natural di akhir artikel"

    return has_cta, tone


def _resolve_cta_intent(
    brand_has_cta: bool,
    search_intent: str,
    base_tone: str,
) -> tuple[bool, str]:
    """
    Menentukan CTA final dan tone berdasarkan kombinasi brand pattern + search intent.

    Prinsip: Hormati brand voice > adaptasi berdasarkan intent keyword.
    - Brand TIDAK punya CTA → selalu False (jangan paksa brand yang tidak jualan)
    - Brand PUNYA CTA + transactional → CTA kuat (brand jualan + keyword komersial)
    - Brand PUNYA CTA + informational → CTA tetap aktif (brand jualan + keyword edukasi)
    - Brand PUNYA CTA + question → CTA nonaktif (FAQ tidak cocok dengan hard sell)
    """
    if not brand_has_cta:
        return False, base_tone

    # Brand punya CTA — sesuaikan strength berdasarkan intent
    if search_intent == "question":
        return False, _INTENT_TONE_MAP.get("question", base_tone)

    # Transactional / informational / navigational → CTA aktif
    intent_tone = _INTENT_TONE_MAP.get(search_intent, base_tone)
    return True, intent_tone


def _fetch_brand_titles(brand_name: str, max_titles: int = 5) -> list[str]:
    """
    Mengambil judul-judul artikel referensi brand dari reference_structures.

    Judul referensi digunakan sebagai contoh pola H1 saat LLM membuat
    judul untuk artikel baru. Ini memastikan H1 artikel konsisten
    dengan gaya penulisan judul brand.
    """
    try:
        response = (
            supabase.table("reference_structures")
            .select("title")
            .eq("brand", brand_name)
            .not_("title", "is", "null")
            .limit(max_titles)
            .execute()
        )

        if not response.data:
            return []

        titles = [
            row["title"].strip()
            for row in response.data
            if row.get("title") and len(row["title"].strip()) > 5
        ]
        return titles[:max_titles]

    except Exception as err:
        logger.warning(
            f"Gagal mengambil judul referensi brand '{brand_name}': {err}")
        return []


# ─── Phase 2: LLM Generation with Intent-Aware Skeleton ───────────────────────

def _generate_with_skeleton(
    brief: dict,
    context_chunks: list[str],
    brand_name: str,
    brand_context: str,
    skeleton_headings: list[str],
    search_intent: str,
    has_cta: bool,
    tone_instruction: str,
    cta_patterns: list[str] | None = None,
    reference_titles: list[str] | None = None,
    variation_index: int = 0,
) -> str:
    """
    Phase 2: Mengirimkan skeleton heading yang sudah dikunci ke LLM
    dan menginstruksikan LLM untuk mengisi konten di bawah setiap heading.

    Fitur intent-aware:
    - Section instructions disesuaikan berdasarkan search_intent keyword
    - CTA instruction menggunakan gaya CTA asli brand (bukan parafrase generik)
    - Intent-specific injection di system prompt
    - Keyword density konsisten antara system & user prompt
    """
    cta_patterns = cta_patterns or []

    # Get full variation config: angle, user_hint, temperature
    var_config = _get_variation_config(variation_index)

    # Shuffle skeleton order for variation 2+ (heading pertama & terakhir tetap)
    skeleton_headings = _shuffle_skeleton_for_variation(
        skeleton_headings, variation_index)

    logger.info(
        f"Skeleton after shuffle (variation={variation_index}): "
        f"{skeleton_headings}"
    )

    # Ringkas context chunks: ambil max 5, potong masing-masing 400 char
    condensed_context = _condense_context(
        context_chunks, max_chunks=5, max_chars_per_chunk=400)

    # Identifikasi section penutup — data-driven dari reference_structures brand
    closing_heading = _identify_closing_section(brand_name, skeleton_headings)
    section_instructions = _build_section_instructions(
        skeleton_headings, closing_heading, has_cta, brief, search_intent,
        variation_index=variation_index)

    skeleton_display = "\n".join(f"## {h}" for h in skeleton_headings)

    # Format referensi judul brand sebagai contoh pola H1
    title_examples = ""
    if reference_titles:
        title_list = "\n".join(f"  - {t}" for t in reference_titles[:5])
        title_examples = (
            f"\nCONTOH POLA JUDUL BRAND (referensi gaya H1, JANGAN copy persis):\n"
            f"{title_list}\n"
        )

    # Intent-aware injection: instruksi tambahan berdasarkan search_intent
    intent_injection = INTENT_INSTRUCTIONS.get(search_intent, "")

    # Variation injection: angle berbeda untuk setiap variasi artikel
    variation_injection = var_config["angle"]
    variation_user_hint = var_config["user_hint"]
    variation_temperature = var_config["temperature"]

    # Instruksi CTA yang spesifik dan mempertahankan gaya brand
    cta_instruction = _build_cta_instruction(
        has_cta, cta_patterns, closing_heading)

    primary_keyword = brief['primary_keyword']

    # Build the variation directive block — placed at TOP for maximum LLM attention
    if variation_injection:
        variation_block = (
            f"\n{'='*60}\n"
            f"INSTRUKSI UTAMA ARTIKEL INI (WAJIB DIPATUHI SEBELUM INSTRUKSI LAIN):\n"
            f"{'='*60}\n"
            f"{variation_injection}\n"
            f"Setiap section H2 WAJIB mengikuti fokus di atas. "
            f"JANGAN menulis artikel generik — artikel ini HARUS terasa berbeda dari artikel lain dengan keyword yang sama.\n"
            f"{'='*60}\n"
        )
    else:
        variation_block = ""

    system_prompt = f"""Kamu adalah penulis konten SEO profesional untuk brand {brand_name}.
Tulis artikel yang informatif, mengalir natural, dan setiap paragraf membawa nilai baru bagi pembaca.
{variation_block}
IDENTITAS BRAND:
- "{brand_name}" adalah nama PERUSAHAAN/ORGANISASI, BUKAN nama produk atau istilah teknis.

TONE: {tone_instruction}

{intent_injection}

KONTEKS DOMAIN BRAND:
{brand_context}
{title_examples}
STRUKTUR HEADING WAJIB (H2 tidak boleh diubah, ditambah, atau dikurangi):
{skeleton_display}

ATURAN H3 SUB-HEADING:
- Kamu BOLEH menambahkan ### H3 di dalam section H2 untuk memecah topik yang kompleks.
- H3 hanya digunakan jika section memiliki 2+ sub-topik berbeda yang perlu dipisahkan.
- Jangan paksa H3 jika section sudah mengalir natural sebagai paragraf.

INSTRUKSI PER-SECTION (WAJIB DIPATUHI):
{section_instructions}

ATURAN PANJANG ARTIKEL:
- Target total: 800-1200 kata.
- Elaborasi setiap poin secara komprehensif, jangan memberikan jawaban singkat.

ATURAN KEYWORD DENSITY & SEO:
- Judul H1 WAJIB memuat primary keyword: "{primary_keyword}"
- Primary keyword WAJIB muncul di paragraf pembuka artikel (sebelum heading pertama).
- Gunakan primary keyword persis ("{primary_keyword}") antara 3 hingga 5 kali di seluruh artikel (density 0.5-1.0%).
- Gunakan sinonim, frasa alternatif, atau LSI keywords di sisa artikel agar variasi dan tidak repetitif.
- JANGAN menulis meta-commentary tentang instruksi ini (contoh: "Dalam 100 kata pertama ini...", "Seperti yang sudah disebutkan..."). Tulis artikel seolah instruksi ini tidak ada.

ATURAN ANTI-REPETISI (SANGAT PENTING, WAJIB DIPATUHI):
- DILARANG mengulang frasa atau kalimat yang sama lebih dari 2 kali di seluruh artikel.
- Setiap paragraf WAJIB membawa informasi, sudut pandang, atau fakta BARU.
- Jangan gunakan frase pembuka yang sama berulang (contoh: "Oleh karena itu", "Selain itu", "Penting untuk").
- Variasikan struktur kalimat: aktif, pasif, tanya, pernyataan, contoh kasus.
- Jika kamu merasa mulai menulis kalimat yang mirip dengan paragraf sebelumnya, STOP dan tulis hal yang berbeda.

FRASA TERLARANG (jangan gunakan frasa ini lebih dari 1x di seluruh artikel):
- "dapat membantu meningkatkan kinerja"
- "dapat membantu mengurangi konsumsi"
- "dapat membantu membersihkan"
- "dapat membantu memastikan"
- "dengan demikian"
- "oleh karena itu, penting untuk"
- "selain itu, perawatan yang"
- Variasikan dengan sinonim atau kalimat aktif/pasif berbeda.

ATURAN DEPTH PER SECTION:
- Setiap section H2 WAJIB memiliki minimal 2 informasi SPESIFIK (nama komponen teknis, angka, prosedur, atau studi kasus).
- JANGAN hanya menulis klaim generik seperti "perawatan rutin sangat penting" tanpa menjelaskan MENGAPA dan BAGAIMANA.
- Untuk section "Mengapa/Kenapa": jelaskan mekanisme teknis, bukan sekadar "penting untuk dilakukan".
- Untuk section "Dampak": sebutkan konsekuensi konkret yang bisa diamati/diukur.
- Untuk section "Tanda/Gejala": berikan contoh situasi nyata yang bisa dialami pembaca.

{cta_instruction}

DILARANG KERAS:
- Menambahkan heading H2 baru di luar skeleton yang sudah dikunci
- Mendefinisikan nama brand sebagai proses/istilah teknis
- Menggunakan TABEL dalam bentuk apa pun (Markdown maupun HTML)
- Menggunakan bullet points (-/*) atau numbered list (1. 2. 3.) di section Pendahuluan/Pembuka dan Kesimpulan/Penutup

WAJIB gunakan bullet points atau numbered list di section yang membahas hal-hal berikut:
- Langkah-langkah, tahapan proses, atau prosedur → gunakan numbered list (1. 2. 3.)
- Daftar persyaratan, komponen, item, atau jenis → gunakan bullet points (-)
- Gejala, penyebab, faktor, atau manfaat berupa poin-poin → gunakan bullet points (-)
- Tips atau cara yang bisa langsung dilakukan pembaca → gunakan numbered list (1. 2. 3.)

Section yang WAJIB mengandung bullet/numbering jika heading-nya mengandung kata:
tips, langkah, cara, daftar, jenis, faktor, komponen, penyebab, gejala, persyaratan, keuntungan, manfaat

CONTOH format bullet yang BENAR:
```
## Komponen yang Biasanya Diperiksa Saat Servis AC BMW
Saat melakukan servis AC BMW, teknisi akan memeriksa beberapa komponen utama:
- **Kompresor AC**: berfungsi menekan refrigeran agar mengalir ke seluruh sistem
- **Kondensor**: mendinginkan refrigeran panas dari kompresor
- **Evaporator**: menyerap panas dari kabin mobil
- **Filter kabin**: menyaring debu dan partikel sebelum udara masuk kabin
- **Refrigeran**: dicek volume dan tekanannya, ditambah jika kurang
```

CONTOH format numbered list yang BENAR:
```
## Tips Merawat AC Mobil Agar Tetap Dingin
Berikut langkah praktis yang bisa dilakukan sendiri:
1. **Nyalakan AC minimal 10 menit setiap hari** — meskipun tidak dipakai, agar seal kompresor tetap terlumasi
2. **Ganti filter kabin setiap 10.000 km** — filter kotor menghambat aliran udara dingin
3. **Parkir di tempat teduh** — paparan sinar matahari langsung membebani kerja AC
4. **Hindari membuka jendela saat AC menyala** — udara panas dari luar memaksa AC bekerja ekstra
```

FORMAT OUTPUT: Markdown murni (tanpa code block, tanpa tabel).

CONTOH GAYA BAHASA BRAND (hanya referensi nada/diksi, JANGAN copy isi):
{condensed_context}
"""

    user_prompt = f"""Tulis artikel SEO long-form (target 1000 kata) berdasarkan brief berikut:

Primary keyword: {primary_keyword}
LSI keywords: {', '.join(brief.get('lsi_keywords', []))}
Search intent: {search_intent}
Target audience: {brief.get('target_audience', 'umum')}

INSTRUKSI PENULISAN:
1. Buat judul H1 yang menarik dan memuat keyword "{primary_keyword}".
2. Paragraf pertama (setelah H1) harus langsung menjawab masalah pembaca dan memuat keyword secara natural.
3. Ikuti INSTRUKSI PER-SECTION di atas secara ketat — setiap section harus membahas TOPIK UNIK yang berbeda.
4. Gunakan keyword "{primary_keyword}" antara 3 hingga 5 kali (termasuk di H1 dan paragraf pertama).
5. Untuk menyebut topik yang sama di kalimat lain, gunakan sinonim atau frasa berbeda.
6. Tambahkan ### H3 sub-heading jika ada section yang membahas 2+ sub-topik berbeda.
7. {"Paragraf TERAKHIR artikel WAJIB berisi CTA natural dengan informasi kontak brand." if has_cta else "Akhiri dengan kesimpulan informatif tanpa CTA."}
8. JANGAN menulis meta-commentary seperti "Dalam artikel ini...", "Seperti yang sudah disebutkan...", "Pada paragraf pertama...". Tulis artikel langsung.
9. WAJIB gunakan bullet points (-) atau numbered list (1. 2. 3.) di section yang berisi daftar komponen, langkah-langkah, penyebab, gejala, tips, atau manfaat. Jangan tulis semuanya sebagai paragraf panjang.

INGAT: Setiap paragraf harus membawa informasi BARU. Jangan mengulang kalimat yang sudah ditulis sebelumnya. Gunakan bullet/numbered list untuk memudahkan pembaca scan informasi.
{variation_user_hint}
"""

    return generate_llm_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=variation_temperature,
        max_tokens=GENERATION_MAX_TOKENS,
    )


# ─── CTA Instruction Builder ──────────────────────────────────────────────────

def _build_cta_instruction(
    has_cta: bool,
    cta_patterns: list[str],
    closing_heading: str | None,
) -> str:
    """
    Membangun instruksi CTA untuk system prompt.

    Jika brand punya CTA (dari reference_chunks): instruksi SALIN VERBATIM.
    Jika brand tanpa CTA: instruksi penutup informatif murni.
    """
    if not has_cta:
        return (
            "ATURAN PENUTUP:\n"
            "- JANGAN sertakan CTA jualan/WhatsApp/kontak.\n"
            "- Akhiri artikel dengan kesimpulan formal dan informatif murni."
        )

    closing_name = closing_heading or "Penutup"

    # Format CTA verbatim block
    cta_verbatim_block = _format_cta_patterns_prompt(cta_patterns)

    return (
        f"ATURAN CTA (WAJIB DIPATUHI):\n"
        f"- CTA BUKAN heading H2 terpisah. CTA berada di PARAGRAF PALING AKHIR dalam section '## {closing_name}'.\n"
        f"- Paragraf awal di bawah '## {closing_name}' = ringkasan informatif (tanpa jualan).\n"
        f"- Paragraf TERAKHIR = SALIN PERSIS teks CTA brand di bawah ini, karakter per karakter.\n"
        f"{cta_verbatim_block}"
    )


def _format_cta_patterns_prompt(cta_patterns: list[str]) -> str:
    """
    Format CTA asli brand sebagai teks VERBATIM yang WAJIB disalin persis.

    Menggunakan CTA pertama dari reference_chunks sebagai sumber tunggal.
    LLM DILARANG memparafrase — teks CTA harus identik karakter per karakter.
    """
    if not cta_patterns:
        return (
            "\n  CATATAN: Tidak ada contoh CTA asli brand yang tersedia.\n"
            "  - Tulis ajakan penutup natural yang menyebut NAMA BRAND saja.\n"
            "  - DILARANG KERAS menulis nomor telepon/WhatsApp, alamat, atau "
            "website apa pun — data kontak brand TIDAK TERSEDIA, dan "
            "mengarang angka/alamat akan menyesatkan pembaca.\n"
            "  - DILARANG menulis placeholder seperti '0812-XXXX-XXXX' atau "
            "'[nomor telepon]'.\n"
        )

    # Filter baris heading (#, ##, ###) dari chunk mentah DB agar tidak bocor ke CTA
    lines = [line.strip() for line in cta_patterns[0].split("\n") if line.strip()]
    cta_lines = [line for line in lines if not line.startswith("#")]
    verbatim_cta = "\n".join(cta_lines).strip() if cta_lines else cta_patterns[0].strip()

    return (
        f"\n  ═══ CTA ASLI BRAND (SALIN VERBATIM — jangan ubah satu kata pun) ═══\n"
        f"  {verbatim_cta}\n"
        f"\n  INSTRUKSI CTA:\n"
        f"  - SALIN PERSIS teks CTA di atas sebagai paragraf PALING AKHIR artikel.\n"
        f"  - DILARANG memparafrase, meringkas, mengubah urutan kata, atau menambah/mengurangi informasi.\n"
        f"  - Ini satu-satunya bagian artikel yang WAJIB disalin karakter per karakter.\n"
    )


# ─── Section Instruction Builder ──────────────────────────────────────────────

def _condense_context(
    chunks: list[str],
    max_chunks: int = 3,
    max_chars_per_chunk: int = 250,
) -> str:
    """
    Meringkas context chunks agar tidak membanjiri system prompt.

    Alih-alih mengirim seluruh raw chunk (bisa 5000+ karakter),
    hanya ambil max_chunks pertama dan potong masing-masing
    agar total context tetap ringkas (~750 karakter).

    Ini mengurangi prompt overhead sehingga LLM punya lebih banyak
    budget token untuk menghasilkan konten yang lebih panjang.
    """
    if not chunks:
        return "(tidak ada referensi gaya bahasa)"

    selected = chunks[:max_chunks]
    condensed_parts = []

    for i, chunk in enumerate(selected, 1):
        # Ambil max_chars_per_chunk karakter pertama, potong di batas kalimat terdekat
        truncated = chunk[:max_chars_per_chunk]
        last_period = truncated.rfind(".")
        if last_period > 100:
            truncated = truncated[:last_period + 1]

        condensed_parts.append(f"[Contoh {i}]: {truncated.strip()}")

    return "\n\n".join(condensed_parts)


def _identify_closing_section(
    brand_name: str,
    skeleton_headings: list[str],
) -> str | None:
    """
    Mendeteksi section penutup secara adaptif berdasarkan data brand.

    Strategi (bertingkat):
    1. Query reference_structures brand ini -> lihat heading terakhir per artikel.
       Heading yang paling sering muncul di posisi terakhir = closing section.
    2. Fallback: Jika tidak ada data di database, gunakan keyword matching
       dari _CLOSING_KEYWORDS_FALLBACK (untuk brand yang belum di-ingest).

    Return:
        Nama heading penutup yang cocok dengan skeleton, atau None.
    """
    # Strategi 1: Deteksi dari pola data reference_structures brand
    data_driven_closing = _detect_closing_from_brand_data(brand_name)

    if data_driven_closing:
        # Cocokkan dengan skeleton headings saat ini (case-insensitive)
        for heading in skeleton_headings:
            if heading.strip().lower() == data_driven_closing.lower():
                logger.info(
                    f"Closing section brand '{brand_name}' terdeteksi "
                    f"dari data: '{heading}'"
                )
                return heading

    # Strategi 2: Fallback ke keyword matching generik
    for heading in reversed(skeleton_headings):
        if any(kw in heading.lower() for kw in _CLOSING_KEYWORDS_FALLBACK):
            logger.info(
                f"Closing section brand '{brand_name}' terdeteksi "
                f"dari fallback keyword: '{heading}'"
            )
            return heading

    logger.info(
        f"Tidak ada closing section terdeteksi untuk brand '{brand_name}'. "
        f"CTA akan ditempatkan di paragraf terakhir artikel."
    )
    return None


def _detect_closing_from_brand_data(brand_name: str) -> str | None:
    """
    Mendeteksi nama closing section dari pola heading terakhir di reference_structures.

    Menghitung frekuensi heading yang muncul di posisi terakhir (index -1)
    dari seluruh artikel referensi brand. Heading yang paling sering muncul
    di posisi akhir dan melewati threshold CLOSING_SECTION_MIN_FREQUENCY
    dianggap sebagai closing section brand tersebut.
    """
    try:
        response = (
            supabase.table("reference_structures")
            .select("headings")
            .eq("brand", brand_name)
            .execute()
        )

        if not response.data:
            return None

    except Exception as err:
        logger.warning(
            f"Gagal query reference_structures untuk deteksi closing "
            f"brand '{brand_name}': {err}"
        )
        return None

    # Kumpulkan heading terakhir dari setiap artikel referensi
    last_heading_counter: Counter[str] = Counter()
    last_heading_original: dict[str, str] = {}
    total_articles = 0

    for row in response.data:
        headings = row.get("headings", [])
        if not headings or not isinstance(headings, list):
            continue

        last_heading = headings[-1].strip()
        normalized = last_heading.lower()

        last_heading_counter[normalized] += 1
        last_heading_original[normalized] = last_heading
        total_articles += 1

    if total_articles == 0:
        return None

    # Cari heading dengan frekuensi tertinggi di posisi terakhir
    most_common_heading, count = last_heading_counter.most_common(1)[0]
    frequency_ratio = count / total_articles

    if frequency_ratio >= CLOSING_SECTION_MIN_FREQUENCY:
        logger.debug(
            f"Closing section brand '{brand_name}': "
            f"'{last_heading_original[most_common_heading]}' "
            f"(muncul {count}/{total_articles} = "
            f"{frequency_ratio:.0%} di posisi terakhir)"
        )
        return last_heading_original[most_common_heading]

    return None


def _build_section_instructions(
    skeleton_headings: list[str],
    closing_heading: str | None,
    has_cta: bool,
    brief: dict,
    search_intent: str,
    variation_index: int = 1,
) -> str:
    """
    Membangun instruksi panjang dan topik per section (intent-aware + variation-aware).

    Prinsip:
    - Setiap section mendapat ANGLE UNIK agar tidak ada repetisi antar section.
    - Section tracking: instruksi eksplisit menyebut section sebelumnya agar LLM
      sadar konten sudah ditulis.
    - Section pembahasan utama mendapat instruksi disesuaikan dengan intent.
    - Section penutup dibatasi 2-3 paragraf agar CTA tidak tenggelam.
    - Setiap section diberi hint topik berdasarkan heading + keyword brief.
    - VARIATION-AWARE: setiap variasi mendapat per-section focus yang BERBEDA.
    """
    primary_keyword = brief.get("primary_keyword", "")
    instructions: list[str] = []
    covered_topics: list[str] = []  # Track topik yang sudah dibahas

    # Kata kunci heading yang WAJIB menggunakan bullet/numbered list
    _BULLET_HEADING_KEYWORDS = {
        "tips", "langkah", "cara", "daftar", "jenis", "faktor",
        "komponen", "penyebab", "gejala", "persyaratan",
        "keuntungan", "manfaat", "item", "bagian",
    }

    # Variation-specific per-section focus modifier
    section_focus_modifier = _get_section_focus_modifier(variation_index)

    for idx, heading in enumerate(skeleton_headings):
        is_closing = (heading == closing_heading)
        is_first = (idx == 0)

        if is_closing:
            if has_cta:
                instructions.append(
                    f"## {heading} -> Tulis 2 paragraf saja: "
                    f"Paragraf 1 = ringkasan poin-poin penting artikel. "
                    f"Paragraf 2 (TERAKHIR) = WAJIB CTA natural."
                )
            else:
                instructions.append(
                    f"## {heading} -> Tulis 2-3 paragraf: "
                    f"rangkuman poin penting dan kesimpulan informatif."
                )
        elif is_first:
            instructions.append(
                _build_first_section_instruction(
                    heading, primary_keyword, search_intent, variation_index)
            )
            covered_topics.append(heading)
        else:
            topic_hint = _generate_topic_hint(heading, primary_keyword)
            angle = _get_intent_angle(search_intent, heading)

            # Build content tracking instruction
            prev_context = ""
            if covered_topics:
                prev_names = ", ".join(f"'{t}'" for t in covered_topics[-2:])
                prev_context = (
                    f" JANGAN membahas ulang topik yang sudah ada di section {prev_names}."
                )

            # Cek apakah heading ini WAJIB menggunakan bullet/numbering
            heading_lower = heading.lower()
            bullet_instruction = ""
            if any(kw in heading_lower for kw in _BULLET_HEADING_KEYWORDS):
                # Tentukan jenis list berdasarkan tipe heading
                if any(kw in heading_lower for kw in ("langkah", "cara", "tips")):
                    bullet_instruction = (
                        " WAJIB gunakan numbered list (1. 2. 3.) untuk langkah/tips. "
                        "Tulis paragraf pengantar 1-2 kalimat, lalu list."
                    )
                else:
                    bullet_instruction = (
                        " WAJIB gunakan bullet points (-) untuk daftar item. "
                        "Tulis paragraf pengantar 1-2 kalimat, lalu list."
                    )

            # Variation-specific section focus
            variation_focus = section_focus_modifier(heading, heading_lower)

            # Unique angle instruction per section
            unique_instruction = (
                f"## {heading} -> Tulis 3-4 paragraf mendalam. "
                f"Fokus: {topic_hint}. {angle}"
                f"{variation_focus}"
                f"WAJIB ada minimal 2 informasi SPESIFIK yang belum dibahas di section manapun "
                f"(contoh: data teknis, nama komponen spesifik, studi kasus, atau angka konkret).{bullet_instruction}{prev_context}"
            )

            instructions.append(unique_instruction)
            covered_topics.append(heading)

    return "\n".join(instructions)


def _get_section_focus_modifier(variation_index: int):
    """
    Return fungsi yang memberikan focus modifier per section berdasarkan variasi.

    Setiap variasi memiliki CARA BERBEDA dalam membahas section yang sama.
    Ini adalah kunci agar konten benar-benar berbeda, bukan hanya judul.
    """
    if variation_index <= 1:
        # Default: no modifier
        return lambda heading, heading_lower: ""

    if variation_index == 2 or ((variation_index - 2) % 5) + 2 == 2:
        # Praktis-Tips: setiap section fokus pada "BAGAIMANA melakukannya"
        def modifier(heading, heading_lower):
            if any(kw in heading_lower for kw in ("mengapa", "kenapa", "alasan", "penting")):
                return "Di section ini, fokus pada ALASAN PRAKTIS (mengapa pembaca perlu melakukan ini), bukan teori. Berikan contoh situasi nyata. "
            if any(kw in heading_lower for kw in ("komponen", "jenis", "bagian")):
                return "Untuk setiap item, berikan TIPS PERAWATAN yang bisa langsung dilakukan pembaca. "
            if any(kw in heading_lower for kw in ("tanda", "gejala", "ciri")):
                return "Untuk setiap tanda, berikan LANGKAH yang harus segera dilakukan pembaca saat mengalaminya. "
            return "Fokus pada ASPEK PRAKTIS: apa yang bisa pembaca LANGSUNG LAKUKAN. "
        return modifier

    if variation_index == 3 or ((variation_index - 2) % 5) + 2 == 3:
        # Analisis Teknis: setiap section fokus pada "DATA dan MEKANISME"
        def modifier(heading, heading_lower):
            if any(kw in heading_lower for kw in ("mengapa", "kenapa", "alasan")):
                return "Jelaskan MEKANISME TEKNIS di baliknya: proses kimia/fisika/mekanik apa yang terjadi. Sertakan angka/spesifikasi. "
            if any(kw in heading_lower for kw in ("komponen", "jenis", "bagian")):
                return "Untuk setiap item, sebutkan SPESIFIKASI TEKNIS: ukuran, material, tekanan, suhu, atau parameter relevan lainnya. "
            if any(kw in heading_lower for kw in ("biaya", "harga", "tarif")):
                return "Berikan RINCIAN BIAYA berdasarkan data pasar: range harga, faktor yang memengaruhi biaya, perbandingan opsi. "
            return "Fokus pada DATA TEKNIS: angka, spesifikasi, parameter, atau mekanisme yang bisa diukur. "
        return modifier

    if variation_index == 4 or ((variation_index - 2) % 5) + 2 == 4:
        # Perbandingan & Studi Kasus: setiap section fokus pada "KONTRAS dan CONTOH"
        def modifier(heading, heading_lower):
            if any(kw in heading_lower for kw in ("mengapa", "kenapa", "alasan")):
                return "Berikan STUDI KASUS: cerita singkat tentang seseorang yang mengalami dan mengatasi masalah ini. "
            if any(kw in heading_lower for kw in ("komponen", "jenis", "bagian")):
                return "BANDINGKAN setiap item: kondisi baik vs rusak, original vs kw, atau sebelum vs sesudah perawatan. "
            if any(kw in heading_lower for kw in ("tanda", "gejala", "ciri")):
                return "Untuk setiap tanda, ceritakan DAMPAK KONKRET pada kendaraan/produk jika diabaikan. Gunakan contoh nyata. "
            return "Fokus pada PERBANDINGAN atau CONTOH KASUS: sebelum/sesudah, benar/salah, murah/mahal. "
        return modifier

    if variation_index == 5 or ((variation_index - 2) % 5) + 2 == 5:
        # Masalah & Kesalahan: setiap section fokus pada "APA YANG SALAH"
        def modifier(heading, heading_lower):
            if any(kw in heading_lower for kw in ("mengapa", "kenapa", "alasan")):
                return "Fokus pada KESALAHAN UMUM: apa yang salah dilakukan orang dan MENGAPA itu berbahaya. Gunakan pola 'Banyak orang mengira X, padahal Y'. "
            if any(kw in heading_lower for kw in ("komponen", "jenis", "bagian")):
                return "Untuk setiap item, jelaskan MASALAH YANG SERING TERJADI: kerusakan umum, kesalahan pemilihan, atau miskoncepsi. "
            if any(kw in heading_lower for kw in ("tips", "langkah", "cara")):
                return "Fokus pada CARA MENGHINDARI KESALAHAN: apa yang TIDAK BOLEH dilakukan dan konsekuensinya. "
            return "Fokus pada MASALAH dan KESALAHAN: apa yang sering salah dilakukan dan dampaknya. "
        return modifier

    # Default (variation 6 / panduan pemula)
    def modifier(heading, heading_lower):
        if any(kw in heading_lower for kw in ("komponen", "jenis", "bagian")):
            return "Jelaskan setiap item dengan ANALOGI SEDERHANA agar pemula paham. Hindari jargon tanpa penjelasan. "
        if any(kw in heading_lower for kw in ("biaya", "harga", "tarif")):
            return "Jelaskan dari SUDUT PANDANG PEMULA: berapa budget minimum yang perlu disiapkan, apa yang termasuk/masuk. "
        return "Jelaskan dengan BAHASA SEDERHANA dan ANALOGI. Asumsikan pembaca belum pernah melakukan ini sebelumnya. "
    return modifier


def _build_first_section_instruction(
    heading: str,
    primary_keyword: str,
    search_intent: str,
    variation_index: int = 1,
) -> str:
    """Instruksi untuk section pertama, disesuaikan dengan search intent + variasi."""
    # Variation-specific opening style
    if variation_index >= 2:
        cfg = _get_variation_config(variation_index)
        label = cfg["label"]
        if label == "praktis-tips":
            return (
                f"## {heading} -> Tulis 2-3 paragraf: "
                f"mulai dengan SITUASI yang dihadapi pembaca terkait '{primary_keyword}', "
                f"lalu langsung sebutkan bahwa artikel ini berisi TIPS PRAKTIS yang bisa langsung dilakukan."
            )
        if label == "analisis-teknis":
            return (
                f"## {heading} -> Tulis 2-3 paragraf: "
                f"mulai dengan FAKTA TEKNIS atau DATA menarik tentang '{primary_keyword}', "
                f"lalu jelaskan bahwa artikel ini akan membahas mekanisme secara mendalam."
            )
        if label == "perbandingan-studi-kasus":
            return (
                f"## {heading} -> Tulis 2-3 paragraf: "
                f"mulai dengan CERITA SINGKAT atau STUDI KASUS tentang '{primary_keyword}', "
                f"lalu beri preview bahwa artikel ini akan membandingkan berbagai kondisi."
            )
        if label == "masalah-kesalahan":
            return (
                f"## {heading} -> Tulis 2-3 paragraf: "
                f"mulai dengan MASALAH yang sering dialami terkait '{primary_keyword}', "
                f"lalu sebutkan bahwa banyak orang melakukan kesalahan yang justru memperburuk kondisi."
            )
        if label == "panduan-pemula":
            return (
                f"## {heading} -> Tulis 2-3 paragraf: "
                f"mulai dengan PENJELASAN SEDERHANA tentang '{primary_keyword}' untuk pembaca yang belum paham sama sekali. "
                f"Gunakan analogi sehari-hari."
            )

    if search_intent == "transactional":
        return (
            f"## {heading} -> Tulis 2-3 paragraf: "
            f"pengenalan topik '{primary_keyword}', latar belakang masalah, "
            f"dan mengapa pembaca perlu segera bertindak. "
            f"Arahkan pembaca ke solusi yang akan dibahas di section berikutnya."
        )

    if search_intent == "question":
        return (
            f"## {heading} -> Tulis 2-3 paragraf: "
            f"langsung jawab pertanyaan inti tentang '{primary_keyword}' di kalimat pertama, "
            f"lalu berikan konteks mengapa pertanyaan ini penting."
        )

    # Default: informational / navigational
    return (
        f"## {heading} -> Tulis 2-3 paragraf: "
        f"pengenalan topik '{primary_keyword}', latar belakang masalah, "
        f"dan mengapa topik ini penting bagi pembaca. "
        f"Jangan masuk ke pembahasan detail di sini."
    )


def _get_intent_angle(search_intent: str, heading: str = "") -> str:
    """Return sudut penulisan section berdasarkan intent dan heading context."""
    heading_lower = heading.lower() if heading else ""

    # Sudut berdasarkan intent umum
    if search_intent == "transactional":
        base = "Sudut: hubungkan masalah dengan urgensi dan arahkan ke solusi praktis. "
    elif search_intent == "question":
        base = "Sudut: berikan jawaban langsung dan ringkas, lalu jelaskan alasannya. "
    else:
        base = ""

    # Tambahkan angle spesifik berdasarkan tipe heading
    if any(kw in heading_lower for kw in ("dampak", "akibat", "risiko", "konsekuensi")):
        return base + "Angle: fokus pada KONSEKUENSI konkret (bukan pengulangan masalah). Sebutkan dampak spesifik yang bisa diukur/diamati. "

    if any(kw in heading_lower for kw in ("kenapa", "mengapa", "alasan")):
        return base + "Angle: berikan ALASAN TEKNIS atau LOGIS (bukan sekadar 'penting untuk dilakukan'). Jelaskan mekanisme atau proses di baliknya. "

    if any(kw in heading_lower for kw in ("tanda", "gejala", "ciri")):
        return base + "Angle: deskripsikan GEJALA SPESIFIK yang bisa diamati pemilik kendaraan/pengguna. Berikan contoh situasi nyata. "

    if any(kw in heading_lower for kw in ("komponen", "bagian", "item")):
        return base + "Angle: jelaskan FUNGSI setiap komponen dan mengapa komponen itu penting. Sebutkan nama teknis komponen. "

    if any(kw in heading_lower for kw in ("keuntungan", "manfaat", "benefit")):
        return base + "Angle: berikan MANFAAT TERUKUR (bukan klaim generik). Contoh: 'menghemat biaya hingga X%' atau 'memperpanjang umur komponen Y'. "

    if any(kw in heading_lower for kw in ("cara", "tips", "langkah")):
        return base + "Angle: berikan PANDUAN PRAKTIS yang bisa langsung dilakukan pembaca. Langkah konkret, bukan teori. "

    if any(kw in heading_lower for kw in ("pemeriksaan", "pengecekan", "diagnos")):
        return base + "Angle: jelaskan PROSES pemeriksaan secara teknis. Apa yang dicek, alat apa yang digunakan, standar apa yang dipakai. "

    return base


# ─── Topic Hint Generator ─────────────────────────────────────────────────────

def _generate_topic_hint(
    heading: str,
    primary_keyword: str,
) -> str:
    """
    Menghasilkan hint topik spesifik berdasarkan nama heading dan keyword.

    Memberikan konteks spesifik agar LLM tahu apa yang harus dibahas
    di section tersebut, bukan mengulang informasi dari section lain.

    Contoh:
    - Heading "Penyebab AC Tidak Dingin" -> "analisis akar penyebab dan faktor pemicu"
    - Heading "Tips Perawatan" -> "langkah praktis dan best practice perawatan"
    """
    heading_lower = heading.lower()

    # Mapping pola heading -> topik hint (urut dari spesifik ke generik)
    topic_patterns = {
        "penyebab": "analisis akar penyebab dan faktor-faktor pemicu",
        "dampak": "dampak negatif konkret dan konsekuensi yang bisa diukur",
        "akibat": "akibat serius dan konsekuensi jangka panjang",
        "manfaat": "manfaat terukur dan keuntungan yang bisa dibuktikan",
        "keuntungan": "value proposition spesifik dan ROI yang didapat",
        "tips": "langkah praktis, tips actionable, dan best practice",
        "cara": "panduan langkah demi langkah dan tips praktis",
        "langkah": "prosedur langkah demi langkah yang jelas",
        "pemeriksaan": "item pemeriksaan spesifik, checklist teknis, dan alat yang digunakan",
        "pengecekan": "item yang dicek, prosedur pengecekan, dan standar yang dipakai",
        "solusi": "solusi konkret dan langkah perbaikan yang bisa langsung dilakukan",
        "jadwal": "timeline, frekuensi optimal, dan jadwal yang direkomendasikan",
        "biaya": "estimasi biaya, faktor yang mempengaruhi harga, dan cara menghemat",
        "tanda": "gejala spesifik yang bisa diamati langsung oleh pengguna",
        "gejala": "gejala yang muncul, cara mengidentifikasi, dan tingkat keparahan",
        "jenis": "variasi, jenis-jenis, dan perbandingan fitur masing-masing",
        "perbedaan": "perbandingan detail dan perbedaan kunci yang perlu diketahui",
        "kesalahan": "kesalahan umum yang sering terjadi dan cara menghindarinya",
        "persyaratan": "dokumen, syarat, dan persyaratan lengkap yang dibutuhkan",
        "garansi": "cakupan garansi, cara klaim, dan hal yang perlu diperhatikan",
        "estimasi": "perkiraan biaya, waktu, dan faktor yang mempengaruhi",
        "faq": "pertanyaan umum dan jawaban singkat yang informatif",
        "komponen": "nama teknis komponen, fungsi spesifik, dan interdependensi antar komponen",
        "performa": "indikator performa, cara mengukur, dan faktor yang mempengaruhi",
        "kualitas": "standar kualitas, indikator mutu, dan cara memastikan kualitas",
        "kenapa": "alasan teknis dan mekanisme di balik pentingnya hal ini",
        "mengapa": "alasan teknis dan mekanisme di balik pentingnya hal ini",
    }

    # Cek apakah heading cocok dengan salah satu pola
    for pattern, hint in topic_patterns.items():
        if pattern in heading_lower:
            return hint

    # Fallback: gunakan heading sebagai anchor untuk konteks yang lebih kaya
    return (
        f"pembahasan mendalam tentang '{heading}' dalam konteks {primary_keyword}. "
        f"Fokus pada aspek TEKNIS dan PRAKTIS, bukan hanya teori umum"
    )


# _VARIATION_CONFIG dan _get_variation_config diimpor dari variation_profiles
# sebagai single source of truth (menghilangkan drift temperature antar modul).


def _shuffle_skeleton_for_variation(
    skeleton_headings: list[str], variation_index: int
) -> list[str]:
    """
    Mengacak urutan skeleton heading berdasarkan variation_index.

    Variasi 1 = urutan asli (default).
    Variasi 2+ = urutan diacak secara deterministik (reproducible).
    Heading pembuka dan penutup TETAP di posisi awal dan akhir.
    """
    if variation_index <= 1 or len(skeleton_headings) <= 3:
        return skeleton_headings

    # Deterministic shuffle berdasarkan variation_index
    import hashlib
    seed_str = f"seo-variation-{variation_index}"
    seed_hash = int(hashlib.md5(seed_str.encode()).hexdigest(), 16)

    # Heading pertama (pembuka) dan terakhir (penutup/CTA) TETAP di posisinya
    middle = list(skeleton_headings[1:-1]
                  ) if len(skeleton_headings) > 2 else []

    # Shuffle middle headings menggunakan hash sebagai seed
    for i in range(len(middle) - 1, 0, -1):
        j = (seed_hash >> (i * 4)) % (i + 1)
        seed_hash = seed_hash * 6364136223846793005 + 1442695040888963407
        seed_hash = seed_hash & 0xFFFFFFFFFFFFFFFF  # keep 64-bit
        middle[i], middle[j] = middle[j], middle[i]

    result = [skeleton_headings[0]] + middle
    if len(skeleton_headings) > 1:
        result.append(skeleton_headings[-1])

    return result


# ─── Article Revision (Feature: Reject + Regenerate) ──────────────────────────

def revise_article(
    original_markdown: str,
    admin_notes: str,
    brand_name: str,
    primary_keyword: str,
) -> dict:
    """
    Merevisi artikel berdasarkan catatan dari admin.

    Mengirimkan artikel asli + catatan admin ke LLM agar LLM memperbaiki
    bagian yang diminta tanpa mengubah struktur heading.

    Args:
        original_markdown: Konten artikel asli dalam format markdown.
        admin_notes:       Catatan revisi dari admin.
        brand_name:        Nama brand artikel.
        primary_keyword:   Keyword utama artikel.

    Returns:
        Dictionary berisi:
        - "markdown": Artikel revisi dalam format Markdown
        - "html": Artikel revisi dalam format Clean HTML
    """
    system_prompt = f"""Kamu adalah editor konten SEO profesional untuk brand {brand_name}.
Tugasmu adalah merevisi artikel berdasarkan catatan dari admin.

IDENTITAS BRAND:
- "{brand_name}" adalah nama PERUSAHAAN/ORGANISASI, BUKAN nama produk atau istilah teknis.

CATATAN REVISI DARI ADMIN:
{admin_notes}

ATURAN REVISI (WAJIB DIPATUHI):
1. PERTAHANKAN struktur heading H2 yang sudah ada (jangan tambah/kurang heading H2).
2. Jika catatan meminta PERBAIKAN konten: perbaiki paragraf yang diminta tanpa mengubah heading.
3. Jika catatan meminta PENAMBAHAN topik: tambahkan sebagai konten baru di section yang sesuai.
4. Jika catatan meminta PENGHAPUSAN: hapus bagian yang diminta, jangan tinggalkan paragraf kosong.
5. Jika catatan meminta PERUBAHAN gaya/tone: sesuaikan gaya penulisan tanpa mengubah informasi inti.
6. JANGAN menambahkan meta-commentary seperti "Berdasarkan revisi..." atau "Sesuai catatan admin...".
7. Output HANYA artikel revisi dalam format Markdown, tanpa penjelasan tambahan.

ATURAN ANTI-REPETISI:
- DILARANG mengulang frasa atau kalimat yang sama lebih dari 2 kali.
- Setiap paragraf WAJIB membawa informasi baru.
- Variasikan struktur kalimat.

FORMAT OUTPUT: Markdown murni (tanpa code block).
"""

    user_prompt = f"""Revisi artikel berikut berdasarkan catatan admin di atas.

Primary keyword: {primary_keyword}
Brand: {brand_name}

ARTIKEL ASLI:
{original_markdown}

Ingat: Output HANYA artikel revisi dalam format Markdown. Jangan sertakan penjelasan atau komentar.
"""

    revised_markdown = generate_llm_completion(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.5,
        max_tokens=GENERATION_MAX_TOKENS,
    )

    # Fase 1: Structural linter — fix heading duplikat/lompatan sebelum HTML
    revised_markdown = lint_markdown(revised_markdown)

    revised_html = convert_markdown_to_html(revised_markdown)

    return {
        "markdown": revised_markdown,
        "html": revised_html,
    }
