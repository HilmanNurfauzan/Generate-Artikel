"""
Route: POST /api/ingest/zip

Menerima file ZIP berisi folder per brand, masing-masing folder berisi
artikel dalam format PDF. Otomatis chunk, embed, dan ingest ke reference_chunks.

Struktur ZIP yang diharapkan:
    brand_articles.zip
    ├── Eseslo/
    │   ├── artikel-1.pdf
    │   └── artikel-2.pdf
    ├── 26 Motor Bogor/
    │   └── jual-motor-1.pdf
    └── PLN Pusertif/
        └── referensi-1.pdf

Nama folder = nama brand yang akan disimpan di reference_chunks.brand
"""
import io
import zipfile
from typing import Optional

from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks
from pydantic import BaseModel

from app.services.pdf_extractor import extract_text_from_pdf
from app.services.embedder import ingest_brand_article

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


def _process_zip(zip_bytes: bytes, source: str = "external_reference") -> IngestZipResult:
    """
    Proses ZIP di background:
    - Iterasi folder di ZIP → nama folder = brand
    - Untuk setiap PDF → ekstrak teks → chunk → embed → ingest
    """
    result = IngestZipResult(
        total_pdfs=0,
        total_chunks=0,
        brands_processed=[],
        skipped_files=[],
        errors=[],
    )

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        all_names = zf.namelist()

        # Kelompokkan file per folder (brand)
        brand_files: dict[str, list[str]] = {}
        for name in all_names:
            # Skip entri direktori dan file tersembunyi
            if name.endswith("/") or "/." in name or name.startswith("__MACOSX"):
                continue
            if not name.lower().endswith(".pdf"):
                result.skipped_files.append(name)
                continue

            parts = name.split("/")
            if len(parts) < 2:
                # PDF di root ZIP tanpa folder brand → skip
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

                    n_chunks = ingest_brand_article(
                        brand=brand,
                        article_text=text,
                        source=source,
                    )
                    brand_chunks += n_chunks
                    result.total_pdfs += 1

                except Exception as e:
                    result.errors.append(f"{pdf_path}: {str(e)[:200]}")

            if brand_chunks > 0:
                result.brands_processed.append(brand)
                result.total_chunks += brand_chunks

    return result


@router.post(
    "/zip",
    summary="Ingest artikel referensi dari ZIP berisi folder per brand (PDF)",
)
async def ingest_zip(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="File ZIP berisi folder per brand, masing-masing berisi artikel PDF"),
    source: Optional[str] = "external_reference",
    sync: Optional[bool] = False,
):
    """
    Upload ZIP yang berstruktur:
    ```
    brand_articles.zip
    ├── Eseslo/
    │   └── artikel.pdf
    └── 26 Motor Bogor/
        └── artikel.pdf
    ```

    - **sync=false** (default): proses di background, response langsung 202
    - **sync=true**: tunggu sampai selesai, response berisi hasil lengkap
    """
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="File harus berformat .zip")

    zip_bytes = await file.read()

    # Validasi ZIP dan preview brands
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
        raise HTTPException(status_code=400, detail="File tidak valid atau rusak")

    if not pdfs_found:
        raise HTTPException(
            status_code=400,
            detail="Tidak ada file PDF ditemukan di dalam ZIP. Pastikan struktur: BrandFolder/artikel.pdf"
        )

    if sync:
        # Mode sinkron: proses langsung dan return hasil
        result = _process_zip(zip_bytes, source=source)
        return {
            "status": "completed",
            **result.model_dump(),
        }

    # Mode async: proses di background
    background_tasks.add_task(_process_zip, zip_bytes, source)

    return IngestZipAccepted(
        message=f"ZIP diterima. {len(pdfs_found)} PDF dari {len(brands_found)} brand sedang diproses di background.",
        total_pdfs_found=len(pdfs_found),
        brands_found=brands_found,
    )


@router.get(
    "/brands",
    summary="List brand yang sudah memiliki reference_chunks",
)
def list_ingested_brands():
    """Tampilkan daftar brand yang sudah diingest beserta jumlah chunk-nya."""
    from app.core.supabase_client import supabase

    result = supabase.rpc("count_chunks_per_brand").execute()

    if not result.data:
        # Fallback: query manual
        res = (
            supabase.table("reference_chunks")
            .select("brand")
            .execute()
        )
        from collections import Counter
        counts = Counter(row["brand"] for row in res.data)
        return [{"brand": b, "chunk_count": c} for b, c in counts.most_common()]

    return result.data
