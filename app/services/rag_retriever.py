from sentence_transformers import SentenceTransformer
from app.core.supabase_client import supabase

model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_all_chunks(brand: str) -> list[str]:
    """
    Ambil SEMUA chunk referensi untuk brand tertentu tanpa similarity filter.
    Dipakai saat jumlah chunk sedikit (≤10) sehingga lebih baik
    kirim semua ke LLM daripada filter berdasarkan keyword.
    """
    result = (
        supabase.table("reference_chunks")
        .select("content")
        .eq("brand", brand)
        .order("id")
        .execute()
    )
    return [row["content"] for row in result.data]


def retrieve_context(primary_keyword: str, brand: str, top_k: int = 3) -> list[str]:
    """
    Ambil top_k chunk paling relevan berdasarkan similarity keyword.
    Dipakai saat jumlah chunk banyak (>10) — membutuhkan RPC match_reference_chunks di Supabase.
    """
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


def detect_brand(keyword_seo: str, confidence_threshold: float = 0.3) -> tuple[str | None, float]:
    """
    Deteksi brand otomatis berdasarkan kemiripan semantik keyword
    dengan reference_chunks yang sudah diingest per brand.

    Return: (brand_name, confidence_score) atau (None, 0.0)
    """
    embedding = model.encode([keyword_seo]).tolist()[0]

    result = supabase.rpc(
        "match_brand_by_keyword",
        {
            "query_embedding": embedding,
            "confidence_threshold": confidence_threshold,
        },
    ).execute()

    if result.data:
        return result.data[0]["brand"], float(result.data[0]["avg_similarity"])
    return None, 0.0


def get_brand_context(brand: str, max_chunks: int = 5) -> str:
    """
    Ambil konten reference_chunks sebagai domain context untuk LLM prompt.
    Menggantikan BRAND_DOMAIN_CONTEXT yang hardcode di config.py.
    """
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