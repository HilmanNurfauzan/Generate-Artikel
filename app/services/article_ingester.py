"""
Layanan untuk meng-ingest artikel yang sudah di-approve ke database referensi.

Ketika admin meng-approve artikel, artikel tersebut otomatis menjadi referensi
untuk generate artikel selanjutnya:
1. Ekstrak heading dari markdown (H2/H3)
2. Chunking teks section-aware
3. Generate embeddings dan simpan ke reference_chunks
4. Simpan metadata struktur ke reference_structures
5. Update brand centroid
"""
import logging

from app.core.supabase_client import supabase
from app.services.embedder import ingest_brand_article
from app.services.qa_gate import extract_h1
from app.services.pdf_extractor import (
    _extract_and_clean_headings,
    _detect_faq_metadata,
    _detect_cta_metadata,
    _classify_content_type_llm,
)

logger = logging.getLogger("article_ingester")


def ingest_approved_article(
    article_id: int | str,
    brand: str,
    markdown_content: str,
    title: str | None = None,
) -> bool:
    """
    Meng-ingest artikel yang sudah di-approve ke database referensi.

    Args:
        article_id:       ID artikel di draft_articles.
        brand:            Nama brand artikel.
        markdown_content: Konten artikel dalam format markdown.
        title:            Judul artikel (opsional, auto-extract dari H1 jika None).

    Returns:
        True jika berhasil, False jika gagal.
    """
    if not markdown_content or len(markdown_content.strip()) < 100:
        logger.warning(
            f"Artikel {article_id} terlalu pendek untuk di-ingest "
            f"({len(markdown_content)} chars)"
        )
        return False

    # Cek apakah artikel ini sudah pernah di-ingest (hindari duplikasi)
    if _is_already_ingested(article_id):
        logger.info(
            f"Artikel {article_id} sudah pernah di-ingest sebelumnya, skip."
        )
        return True

    try:
        # 1. Ekstrak title dari H1 jika tidak diberikan
        if not title:
            title = _extract_h1_title(markdown_content)

        # 2. Ekstrak heading H2/H3 dari markdown
        headings = _extract_and_clean_headings(markdown_content)
        if not headings:
            headings = ["Pendahuluan", "Pembahasan Utama", "Kesimpulan"]
            logger.debug(
                f"Artikel {article_id}: heading tidak terdeteksi, "
                f"menggunakan fallback"
            )

        # 3. Deteksi metadata FAQ dan CTA
        has_faq, faq_position = _detect_faq_metadata(
            markdown_content, headings)
        has_cta = _detect_cta_metadata(markdown_content)

        # 4. Klasifikasi content_type menggunakan LLM
        content_type = _classify_content_type_llm(markdown_content)

        # 5. Simpan metadata struktur ke reference_structures
        supabase.table("reference_structures").insert({
            "brand": brand,
            "title": title,
            "content_type": content_type,
            "headings": headings,
            "has_cta": has_cta,
            "has_faq": has_faq,
            "faq_position": faq_position,
            "source_file": f"approved_article_{article_id}",
            "source_article_id": article_id,
        }).execute()

        logger.info(
            f"Reference structure untuk artikel {article_id} (brand '{brand}') "
            f"berhasil disimpan. title='{title}', headings={len(headings)}"
        )

        # 6. Ingest chunks + embeddings ke reference_chunks
        n_chunks = ingest_brand_article(
            brand=brand,
            article_text=markdown_content,
            source=f"approved_article_{article_id}",
            content_type=content_type,
        )

        logger.info(
            f"Artikel {article_id} berhasil di-ingest: "
            f"{n_chunks} chunks untuk brand '{brand}'"
        )
        return True

    except Exception as err:
        logger.error(
            f"Gagal meng-ingest artikel {article_id}: {err}"
        )
        return False


def _is_already_ingested(article_id: int | str) -> bool:
    """Cek apakah artikel sudah pernah di-ingest berdasarkan source_article_id."""
    try:
        result = (
            supabase.table("reference_structures")
            .select("id")
            .eq("source_article_id", article_id)
            .limit(1)
            .execute()
        )
        return bool(result.data)
    except Exception:
        # Jika kolom belum ada atau error lain, anggap belum di-ingest
        return False


def _extract_h1_title(markdown_content: str) -> str | None:
    """
    Ekstrak judul H1 dari konten markdown.

    Memakai extract_h1 dari qa_gate sebagai satu sumber ekstraksi H1 (D7 fix),
    dengan validasi tambahan panjang minimal untuk kelayakan judul.
    """
    title = extract_h1(markdown_content)
    if title and len(title) > 3:
        return title
    return None
