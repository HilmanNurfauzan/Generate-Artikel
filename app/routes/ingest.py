"""
Route: POST /api/ingest/zip

Menerima file ZIP berisi folder per brand, masing-masing folder berisi
artikel dalam format PDF. Otomatis:
1. Memotong artikel secara Section-Aware
2. Menyimpan chunk & vector embedding ke `reference_chunks`
3. Menganalisis metadata struktur artikel dan menyimpannya ke `reference_structures`
4. Menghitung & memperbarui Vektor Centroid Brand di `brand_centroids`

Struktur ZIP yang diharapkan:
    brand_articles.zip
    ├── Eseslo/
    │   ├── artikel-1.pdf
    │   └── artikel-2.pdf
    ├── 26 Motor Bogor/
    │   └── jual-motor-1.pdf
    └── PLN Pusertif/
        └── referensi-1.pdf
"""
import io
import logging
import zipfile
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from pydantic import BaseModel

from app.services.pdf_extractor import extract_text_from_pdf, extract_article_structure_metadata
from app.services.embedder import ingest_brand_article
from app.core.supabase_client import supabase

logger = logging.getLogger("ingest_route")

router = APIRouter(prefix="/api/ingest", tags=["Ingest Referensi"])


class IngestZipResult(BaseModel):
    total_pdfs: int
    total_chunks: int
    brands_processed: list[str]
    skipped_files: list[str]
    errors: list[str]


class IngestZipAccepted(BaseModel):
    message: str
    total_pdfs_found: int
    brands_found: list[str]
    status: str = "processing"


def _save_reference_structure(brand: str, pdf_filename: str, article_text: str) -> str | None:
    """
    Mengekstrak dan menyimpan metadata struktur artikel ke tabel `reference_structures`.

    Returns:
        content_type artikel ('informasi', 'pertanyaan', 'transaksional'),
        atau None jika ekstraksi gagal.
    """
    try:
        metadata = extract_article_structure_metadata(article_text)

        headings = metadata["headings"]
        if not headings:
            # Fallback jika PDF sangat singkat atau tanpa judul section
            headings = ["Pendahuluan", "Informasi Utama", "Penutup"]

        supabase.table("reference_structures").insert({
            "brand": brand,
            "title": metadata.get("title"),
            "content_type": metadata["content_type"],
            "headings": headings,
            "has_cta": metadata["has_cta"],
            "has_faq": metadata["has_faq"],
            "faq_position": metadata["faq_position"],
            "source_file": pdf_filename,
        }).execute()

        title_info = f" | title='{metadata.get('title', 'N/A')}'" if metadata.get(
            "title") else ""
        logger.info(
            f"Struktur artikel untuk '{pdf_filename}' (brand '{brand}') berhasil disimpan."
            f"{title_info}"
        )
        return metadata["content_type"]

    except Exception as err:
        logger.warning(
            f"Gagal menyimpan reference structure untuk '{pdf_filename}': {err}")
        return None


def _process_zip(zip_bytes: bytes, source: str = "external_reference") -> IngestZipResult:
    """
    Worker penanganan ZIP di background:
    Iterasi folder di ZIP -> nama folder = brand.
    Untuk setiap PDF -> ekstrak teks -> simpan struktur -> chunk & embed -> ingest.
    """
    result = IngestZipResult(
        total_pdfs=0,
        total_chunks=0,
        brands_processed=[],
        skipped_files=[],
        errors=[],
    )

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            all_names = zf.namelist()

            # Kelompokkan file PDF berdasarkan folder Brand
            brand_files: dict[str, list[str]] = {}
            for name in all_names:
                if name.endswith("/") or "/." in name or name.startswith("__MACOSX"):
                    continue
                if not name.lower().endswith(".pdf"):
                    result.skipped_files.append(name)
                    continue

                parts = name.split("/")
                if len(parts) < 2:
                    result.skipped_files.append(name)
                    continue

                brand_folder = parts[0].strip()
                if brand_folder not in brand_files:
                    brand_files[brand_folder] = []
                brand_files[brand_folder].append(name)

            # Proses setiap brand
            for brand, pdf_paths in brand_files.items():
                brand_chunks = 0
                for pdf_path in pdf_paths:
                    try:
                        pdf_bytes = zf.read(pdf_path)
                        text = extract_text_from_pdf(pdf_bytes)

                        if not text or len(text.strip()) < 100:
                            result.skipped_files.append(pdf_path)
                            continue

                        # 1. Simpan Metadata Struktur Artikel (H2, CTA, FAQ, Intent)
                        pdf_filename = pdf_path.split("/")[-1]
                        article_content_type = _save_reference_structure(
                            brand, pdf_filename, text)

                        # 2. Ingest Chunk & Embeddings + Update Brand Centroid
                        # content_type diteruskan agar RAG bisa memfilter berdasarkan jenis konten
                        n_chunks = ingest_brand_article(
                            brand=brand,
                            article_text=text,
                            source=source,
                            content_type=article_content_type,
                        )
                        brand_chunks += n_chunks
                        result.total_pdfs += 1

                    except Exception as err:
                        logger.error(
                            f"Error memproses file '{pdf_path}': {err}")
                        result.errors.append(f"{pdf_path}: {str(err)[:200]}")

                if brand_chunks > 0:
                    result.brands_processed.append(brand)
                    result.total_chunks += brand_chunks

    except Exception as zip_err:
        logger.critical(
            f"File ZIP tidak dapat diproses atau terenkripsi: {zip_err}")
        result.errors.append(f"Fatal ZIP error: {str(zip_err)}")

    return result


@router.post(
    "/zip",
    summary="Ingest artikel referensi dari ZIP berisi folder per brand (PDF)",
)
async def ingest_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...,
                            description="File ZIP berisi folder per brand"),
    source: Optional[str] = "external_reference",
    sync: Optional[bool] = False,
):
    """Endpoint upload ZIP artikel referensi per brand."""
    if not file.filename.endswith(".zip"):
        raise HTTPException(
            status_code=400, detail="File harus berformat .zip")

    zip_bytes = await file.read()

    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            all_names = zf.namelist()
            brands_found = sorted({
                name.split("/")[0].strip()
                for name in all_names
                if "/" in name
                and not name.endswith("/")
                and not name.startswith("__MACOSX")
                and name.lower().endswith(".pdf")
            })
            pdfs_found = [
                name for name in all_names
                if name.lower().endswith(".pdf")
                and not name.startswith("__MACOSX")
            ]
    except zipfile.BadZipFile:
        raise HTTPException(
            status_code=400, detail="File ZIP tidak valid atau rusak")

    if not pdfs_found:
        raise HTTPException(
            status_code=400,
            detail="Tidak ada file PDF ditemukan di dalam ZIP. Pastikan struktur: BrandFolder/artikel.pdf"
        )

    if sync:
        result = _process_zip(zip_bytes, source=source)
        return {
            "status": "completed",
            **result.model_dump(),
        }

    background_tasks.add_task(_process_zip, zip_bytes, source)

    return IngestZipAccepted(
        message=f"ZIP diterima. {len(pdfs_found)} PDF dari {len(brands_found)} brand sedang diproses.",
        total_pdfs_found=len(pdfs_found),
        brands_found=brands_found,
    )


@router.get(
    "/brands",
    summary="List brand yang sudah memiliki reference_chunks & centroids",
)
def list_ingested_brands():
    """Tampilkan daftar brand yang sudah diingest beserta jumlah chunk-nya."""
    try:
        result = supabase.table("brand_centroids").select(
            "brand, total_chunks, updated_at").execute()
        if result.data:
            return result.data
    except Exception as err:
        logger.warning(f"Gagal mengambil brand_centroids: {err}")

    # Fallback jika brand_centroids belum terisi
    res = supabase.table("reference_chunks").select("brand").execute()
    from collections import Counter
    counts = Counter(row["brand"] for row in res.data)
    return [{"brand": b, "total_chunks": c} for b, c in counts.most_common()]
