import logging
from app.services.embedder import get_embedding
from app.core.supabase_client import supabase
from app.core.llm_client import generate_llm_completion

logger = logging.getLogger("brand_detector")

# Threshold minimum similarity agar brand dianggap cocok via vektor.
# Nilai 0.35 mencegah keyword umum/samar salah terhubung ke brand yang tidak relevan.
DEFAULT_CONFIDENCE_THRESHOLD = 0.35

# Model LLM ringan untuk Query Expansion (cepat, ~0.2 detik per panggilan)
EXPANSION_MODEL = "llama-3.1-8b-instant"

# Prompt system untuk Query Expansion — meminta LLM menghasilkan frasa domain/industri
EXPANSION_SYSTEM_PROMPT = """Kamu adalah asisten klasifikasi domain industri.
Tugasmu adalah menerima sebuah keyword SEO, lalu mengeluarkan 5-8 kata kunci
domain/industri yang PALING relevan dengan keyword tersebut.

ATURAN WAJIB:
- Output HANYA berupa kata kunci yang dipisahkan koma, TANPA penjelasan
- Fokus pada industri, sektor bisnis, atau bidang layanan spesifik
- Jangan ulang keyword asli
- Jangan tambahkan nomor, bullet, atau formatting apapun

CONTOH:
Input: "SLO Listrik"
Output: sertifikat laik operasi, instalasi kelistrikan, tegangan rendah, PUSLITBANG, PLN, kontraktor listrik, NIDI

Input: "Servis AC BMW"
Output: bengkel mobil mewah, otomotif premium, air conditioning kendaraan, perawatan mesin, dealer resmi BMW

Input: "Pembuatan Visa Jepang"
Output: imigrasi, kedutaan jepang, dokumen perjalanan, agen visa, paspor, pengurusan dokumen"""


def detect_brand_auto(keyword_seo: str, confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> tuple[str | None, float]:
    """
    Mendeteksi nama brand secara otomatis dari keyword SEO menggunakan 3-Layer matching
    yang diperkuat dengan Query Expansion via LLM.

    Layer 1: Dynamic Name Matching (cek apakah nama brand muncul di keyword)
    Layer 1.5: Query Expansion via LLM (perkaya keyword dengan istilah industri)
    Layer 2: Vector Centroid Similarity (bandingkan vektor expanded keyword vs centroid per brand)
    Layer 3: Chunk Similarity Fallback (bandingkan vektor expanded keyword vs semua chunk)

    Args:
        keyword_seo: Keyword SEO dari input admin.
        confidence_threshold: Batas minimum cosine similarity untuk dianggap match.

    Returns:
        Tuple (nama_brand, score_similarity). Mengembalikan (None, 0.0) jika tidak terdeteksi.
    """
    keyword_lower = keyword_seo.lower().strip()

    # Layer 1: Dynamic Name Matching dari database
    brand_from_name = _match_brand_by_name(keyword_lower)
    if brand_from_name:
        logger.info(f"Brand '{brand_from_name}' terdeteksi via Layer 1 (Name Match) untuk keyword '{keyword_seo}'")
        return brand_from_name, 1.0

    # Layer 1.5: Query Expansion — perkaya keyword dengan konteks domain/industri
    # agar vektor embedding lebih spesifik dan tidak ambigu
    expanded_keyword = _expand_keyword_via_llm(keyword_seo)

    # Layer 2: Fast Centroid Matching via Supabase RPC
    embedding = get_embedding(expanded_keyword)

    brand_from_centroid, centroid_score = _match_brand_by_centroid(embedding, confidence_threshold)
    if brand_from_centroid:
        logger.info(f"Brand '{brand_from_centroid}' terdeteksi via Layer 2 (Centroid) dengan score {centroid_score:.3f}")
        return brand_from_centroid, centroid_score

    # Layer 3: Fallback ke pencocokan chunk individual
    brand_from_chunk, chunk_score = _match_brand_by_chunks(embedding, confidence_threshold)
    if brand_from_chunk:
        logger.info(f"Brand '{brand_from_chunk}' terdeteksi via Layer 3 (Chunk Fallback) dengan score {chunk_score:.3f}")
        return brand_from_chunk, chunk_score

    logger.warning(f"Brand tidak terdeteksi untuk keyword '{keyword_seo}'. Pertimbangkan isi kolom Brand secara manual.")
    return None, 0.0


def _expand_keyword_via_llm(keyword_seo: str) -> str:
    """
    Layer 1.5 (Query Expansion): Memperkaya keyword SEO pendek dengan
    istilah domain/industri yang relevan menggunakan LLM ringan.

    Tujuan: Mengubah keyword ambigu seperti 'SLO Listrik' menjadi vektor
    yang kaya konteks industri agar centroid matching lebih akurat.

    Jika LLM gagal (timeout/rate-limit), fungsi ini secara defensif
    mengembalikan keyword asli tanpa modifikasi (graceful fallback).

    Args:
        keyword_seo: Keyword SEO mentah dari input admin.

    Returns:
        String gabungan keyword asli + frasa ekspansi domain dari LLM.
    """
    try:
        expansion_text = generate_llm_completion(
            system_prompt=EXPANSION_SYSTEM_PROMPT,
            user_prompt=keyword_seo,
            temperature=0.1,
            max_tokens=80,
            groq_model=EXPANSION_MODEL,
        )

        # Gabungkan keyword asli + hasil ekspansi agar vektor embedding
        # tetap mempertahankan makna asli keyword sekaligus diperkaya konteks domain
        enriched_query = f"{keyword_seo} {expansion_text}"
        logger.info(f"Query Expansion untuk '{keyword_seo}': '{expansion_text}'")
        return enriched_query

    except Exception as err:
        # Graceful fallback: jika LLM API down/timeout, gunakan keyword asli
        logger.warning(f"Query Expansion gagal untuk '{keyword_seo}': {err}. Menggunakan keyword asli.")
        return keyword_seo


def _match_brand_by_name(keyword_lower: str) -> str | None:
    """
    Layer 1: Mengecek apakah nama brand yang terdaftar di database
    muncul sebagai substring di dalam keyword.
    Dinamis 100% — daftar brand diambil langsung dari tabel brand_centroids.
    """
    try:
        response = supabase.table("brand_centroids").select("brand").execute()
        registered_brands = [row["brand"] for row in response.data] if response.data else []
    except Exception as err:
        logger.warning(f"Gagal mengambil daftar brand dari database: {err}")
        return None

    for brand_name in registered_brands:
        # Bandingkan nama brand (lowercase) terhadap keyword
        if brand_name.lower() in keyword_lower:
            return brand_name

    return None


def _match_brand_by_centroid(embedding: list[float], threshold: float) -> tuple[str | None, float]:
    """
    Layer 2: Membandingkan vektor keyword terhadap rata-rata vektor (centroid) tiap brand.
    Jauh lebih cepat daripada membandingkan terhadap seluruh chunk satu per satu.
    """
    try:
        response = supabase.rpc("match_brand_by_centroid", {
            "query_embedding": embedding,
            "confidence_threshold": threshold,
        }).execute()

        if response.data:
            top_match = response.data[0]
            return top_match["brand"], float(top_match["similarity"])

    except Exception as err:
        logger.warning(f"Gagal menjalankan match_brand_by_centroid RPC: {err}")

    return None, 0.0


def _match_brand_by_chunks(embedding: list[float], threshold: float) -> tuple[str | None, float]:
    """
    Layer 3 (Fallback): Membandingkan vektor keyword terhadap seluruh chunk di reference_chunks.
    Lebih lambat dari centroid, tetapi berguna jika centroid belum tersedia untuk brand baru.
    """
    try:
        response = supabase.rpc("match_brand_by_keyword", {
            "query_embedding": embedding,
            "confidence_threshold": threshold,
        }).execute()

        if response.data:
            top_match = response.data[0]
            return top_match["brand"], float(top_match["avg_similarity"])

    except Exception as err:
        logger.warning(f"Gagal menjalankan match_brand_by_keyword RPC: {err}")

    return None, 0.0

