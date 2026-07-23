"""
Layanan ekstraksi teks dari file PDF.
Membutuhkan: pip install pdfplumber
"""
import re
import pdfplumber


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Ekstrak teks dari PDF (dalam bentuk bytes).
    Membersihkan artefak umum seperti header/footer berulang.

    Returns:
        Teks bersih siap untuk di-chunk dan di-embed.
    """
    import io
    pages_text: list[str] = []

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    if not pages_text:
        return ""

    full_text = "\n\n".join(pages_text)
    return _clean_text(full_text)


def extract_text_from_pdf_path(file_path: str) -> str:
    """Ekstrak teks dari file PDF berdasarkan path."""
    pages_text: list[str] = []

    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages_text.append(text)

    full_text = "\n\n".join(pages_text)
    return _clean_text(full_text)


def _clean_text(text: str) -> str:
    """Bersihkan artefak umum dari hasil ekstraksi PDF."""
    # Normalisasi baris kosong berlebih
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Hapus baris yang hanya berisi nomor halaman (misal: "- 1 -" atau "1")
    text = re.sub(r"^\s*[-\u2013]\s*\d+\s*[-\u2013]\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Hapus spasi berlebih
    text = re.sub(r" {2,}", " ", text)

    return text.strip()
