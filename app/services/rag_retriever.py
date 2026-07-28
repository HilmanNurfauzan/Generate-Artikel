import re
import logging
from app.core.supabase_client import supabase
# Import model dari embedder agar tidak load model embedding 2x di memory.
# Satu instance model digunakan bersama oleh embedder dan rag_retriever.
from app.services.embedder import model

logger = logging.getLogger("rag_retriever")

# Jumlah maksimum contoh CTA yang diambil untuk menangkap pola CTA khas brand.
# 3 contoh sudah cukup agar LLM memahami gaya CTA tanpa memboroskan token prompt.
MAX_CTA_PATTERNS = 3

# Regex untuk mendeteksi chunk yang mengandung informasi kontak/CTA.
# Diurutkan dari belakang dokumen karena CTA umumnya berada di akhir artikel.
_CTA_FILTER_REGEX = re.compile(
    r"(whatsapp|hubungi|konsultasi|klik|kunjungi|booking|kontak"
    r"|butuh\s+bantuan|wa\.me|silakan\s+hubungi|chat\s+kami)",
    re.IGNORECASE,
)


def retrieve_all_chunks(brand: str) -> list[str]:
    """
    Ambil SEMUA chunk referensi untuk brand tertentu tanpa similarity filter.

    Dipakai saat jumlah chunk sedikit sehingga lebih baik kirim semua ke LLM
    daripada filter berdasarkan keyword. Retrieval murni berdasarkan brand
    tanpa filter content_type (data imbalance membuat filter ini sia-sia).

    Args:
        brand: Nama brand yang dicari chunk-nya.
    """
    try:
        result = (
            supabase.table("reference_chunks")
            .select("content")
            .eq("brand", brand)
            .order("id")
            .execute()
        )
        return [row["content"] for row in result.data]

    except Exception as err:
        logger.warning(
            f"Gagal mengambil semua chunk untuk brand '{brand}': {err}")
        return []


def retrieve_context(
    primary_keyword: str,
    brand: str,
    top_k: int = 3,
) -> list[str]:
    """
    Ambil top_k chunk paling relevan berdasarkan semantic similarity keyword.

    Menggunakan RPC Supabase match_reference_chunks untuk ranking berbasis
    cosine similarity. Pure semantic retrieval tanpa filter content_type.

    Args:
        primary_keyword: Keyword SEO yang sedang digenerate artikelnya.
        brand:           Nama brand yang context-nya diambil.
        top_k:           Jumlah chunk teratas yang diambil.
    """
    try:
        query_embedding = model.encode([primary_keyword]).tolist()[0]

        result = supabase.rpc(
            "match_reference_chunks",
            {
                "query_embedding": query_embedding,
                "match_brand": brand,
                "match_count": top_k,
            },
        ).execute()

        return [row["content"] for row in result.data]

    except Exception as err:
        logger.warning(
            f"Gagal retrieve context untuk keyword '{primary_keyword}': {err}")
        return []


def get_brand_context(brand: str, max_chunks: int = 5) -> str:
    """
    Ambil konten reference_chunks sebagai domain context untuk LLM prompt.

    Menggantikan BRAND_DOMAIN_CONTEXT yang hardcode di config.py.
    """
    try:
        result = (
            supabase.table("reference_chunks")
            .select("content")
            .eq("brand", brand)
            .order("id")
            .limit(max_chunks)
            .execute()
        )
        chunks = [row["content"] for row in result.data]
        return "\n\n".join(chunks) if chunks else ""

    except Exception as err:
        logger.warning(f"Gagal mengambil brand context untuk '{brand}': {err}")
        return ""


def retrieve_brand_cta_patterns(
    brand: str,
    max_patterns: int = MAX_CTA_PATTERNS,
) -> list[str]:
    """
    Mengambil beberapa contoh CTA brand untuk menangkap POLA CTA khas mereka.

    Alih-alih hanya 1 chunk (yang mungkin tidak representatif), fungsi ini
    mengambil hingga max_patterns contoh CTA dari chunk-chunk brand.
    LLM kemudian bisa memahami pola: nama kontak, kanal (WA/telp),
    dan gaya ajakan yang konsisten dari brand tersebut.

    Strategi: Fetch semua chunk brand, filter dengan regex CTA,
    diurutkan dari belakang karena CTA umumnya berada di akhir dokumen.

    Args:
        brand:        Nama brand yang dicari CTA-nya.
        max_patterns: Jumlah maksimum contoh CTA yang diambil (default 3).

    Returns:
        List berisi contoh teks CTA asli brand. Kosong jika brand tidak punya CTA.
    """
    try:
        result = (
            supabase.table("reference_chunks")
            .select("content")
            .eq("brand", brand)
            .order("id", desc=True)
            .execute()
        )

        if not result.data:
            return []

        cta_patterns: list[str] = []
        for row in result.data:
            content = row.get("content", "").strip()
            if not content:
                continue

            if _CTA_FILTER_REGEX.search(content):
                cta_patterns.append(content)

            if len(cta_patterns) >= max_patterns:
                break

        if cta_patterns:
            logger.info(
                f"{len(cta_patterns)} CTA pattern ditemukan untuk brand '{brand}'"
            )
        else:
            logger.info(
                f"Tidak ditemukan CTA pattern untuk brand '{brand}' "
                f" — brand mungkin tidak menggunakan CTA"
            )

        return cta_patterns

    except Exception as err:
        logger.warning(
            f"Gagal mengambil CTA patterns untuk brand '{brand}': {err}")
        return []
