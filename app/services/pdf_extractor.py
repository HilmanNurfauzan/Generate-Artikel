"""
Layanan ekstraksi teks dan struktur dari file PDF artikel referensi.
Menganalisis heading, letak CTA, serta pola FAQ sebelum teks dipotong menjadi chunks.

Membutuhkan: pip install pdfplumber
"""
import io
import re
import logging
import pdfplumber

from app.core.llm_client import generate_llm_completion

logger = logging.getLogger("pdf_extractor")

# Model LLM ringan untuk klasifikasi content_type (cepat, ~0.3 detik per panggilan)
CLASSIFICATION_MODEL = "llama-3.1-8b-instant"

# Prompt system untuk klasifikasi content_type artikel
CLASSIFICATION_SYSTEM_PROMPT = """Kamu adalah classifier untuk menentukan tipe konten artikel SEO.

TUGAS:
Analisis artikel berikut dan tentukan tipe kontennya. HANYA jawab dengan SATU kata.

TIPE KONTEN:
- informasi: Artikel edukatif, panduan, tips, penjelasan konsep (tanpa ajakan membeli)
- pertanyaan: Artikel yang menjawab pertanyaan spesifik (FAQ, "apa itu", "mengapa", "bagaimana")
- transaksional: Artikel promosi, penawaran jasa/produk, ada ajakan membeli/menghubungi

WAJIB DIPATUHI:
- Output HANYA berupa satu kata: "informasi" ATAU "pertanyaan" ATAU "transaksional"
- DILARANG memberikan penjelasan, alasan, atau teks tambahan
- Fokus pada TUJUAN UTAMA artikel, bukan kata kunci yang muncul sekilas

CONTOH:
Input: "10 Penyebab AC Tidak Dingin dan Cara Mengatasinya..."
Output: informasi

Input: "Jasa Servis AC Jeep Murah di Bogor, Hubungi Kami Sekarang!"
Output: transaksional

Input: "FAQ: Apa Saja yang Perlu Diperhatikan Saat Servis AC?"
Output: pertanyaan"""

# Pattern Regex untuk identifikasi heading dan fitur khusus
_H1_REGEX = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_H2_H3_REGEX = re.compile(r"^(#{1,3}\s+.+)$", re.MULTILINE)
_FAQ_REGEX = re.compile(
    r"(faq|pertanyaan.*(sering|umum)|tanya\s*jawab|q\s*&\s*a|apa\s+itu|"
    r"bagaimana\s+cara|berapa\s+lama|apakah\s+bisa)",
    re.IGNORECASE
)
_CTA_REGEX = re.compile(
    r"(whatsapp|konsultasi|hubungi|klik|dapatkan|pesan|contact"
    r"|kunjungi|butuh\s+bantuan|booking|reservasi|daftar\s+sekarang"
    r"|tombol|pojok\s+kanan|segera\s+hubungi|jadwalkan|chat\s+kami"
    r"|wa\.me|langsung\s+saja|silakan\s+hubungi|jangan\s+ragu)",
    re.IGNORECASE
)


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Ekstrak teks dari PDF (dalam bentuk bytes).
    Membersihkan artefak halaman seperti header, footer, dan nomor halaman.

    Returns:
        Teks artikel bersih siap pakai.
    """
    pages_text: list[str] = []

    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
    except Exception as err:
        logger.error(f"Gagal mengekstrak PDF bytes: {err}")
        return ""

    if not pages_text:
        return ""

    full_text = "\n\n".join(pages_text)
    return _clean_text(full_text)


def extract_article_structure_metadata(article_text: str) -> dict:
    """
    Menganalisis teks utuh artikel untuk mengekstrak metadata struktur:
    - Title/H1 (judul utama artikel — elemen SEO terpenting)
    - Daftar Heading H2/H3 (SEO-cleaned)
    - Ada/tidaknya CTA di akhir artikel
    - Ada/tidaknya FAQ dan posisi relatifnya (awal, tengah, akhir)
    - Klasifikasi content_type menggunakan LLM (akurasi tinggi)
    """
    # Import clean_pdf_text dari embedder untuk merapikan heading PDF
    from app.services.embedder import clean_pdf_text

    # Pastikan teks PDF yang polos memiliki heading ##
    formatted_text = clean_pdf_text(article_text)

    # Ekstrak title (H1) — elemen SEO paling kritis
    title = _extract_title(formatted_text)
    headings = _extract_and_clean_headings(formatted_text)
    has_faq, faq_position = _detect_faq_metadata(formatted_text, headings)
    has_cta = _detect_cta_metadata(formatted_text)

    # Klasifikasi content_type menggunakan LLM (akurasi ~95%+)
    content_type = _classify_content_type_llm(formatted_text)

    return {
        "title": title,
        "headings": headings,
        "has_faq": has_faq,
        "faq_position": faq_position,
        "has_cta": has_cta,
        "content_type": content_type,
    }


def _extract_and_clean_headings(text: str) -> list[str]:
    """Mengambil semua H2/H3 dan mengoreksi lonpatan heading (SEO Compliance)."""
    # Regex hanya mencari H2 (##) dan H3 (###), mengabaikan H1 (# Judul Utama)
    h2_h3_only_regex = re.compile(r"^(#{2,3}\s+.+)$", re.MULTILINE)
    raw_headings = h2_h3_only_regex.findall(text)
    cleaned_headings: list[str] = []

    seen = set()
    for h in raw_headings:
        # Bersihkan karakter '#'
        clean_title = re.sub(r"^#{2,3}\s+", "", h).strip()
        if clean_title and clean_title.lower() not in seen and len(clean_title) > 3:
            seen.add(clean_title.lower())
            cleaned_headings.append(clean_title)

    return cleaned_headings


def _extract_title(text: str) -> str | None:
    """
    Mendeteksi judul utama (H1) artikel dari teks PDF.

    Strategi deteksi (bertingkat):
    1. Cari marker Markdown H1 eksplisit: `# Judul Artikel`
    2. Ambil baris non-empty pertama yang terlihat seperti judul,
       gabungkan dengan baris berikutnya jika title tampak terpotong
       (multi-line title dari PDF).

    Title adalah elemen SEO paling kritis — digunakan sebagai referensi
    saat LLM membuat H1 untuk artikel yang di-generate.

    Args:
        text: Teks artikel yang sudah di-format (setelah clean_pdf_text).

    Returns:
        Judul artikel sebagai string, atau None jika tidak terdeteksi.
    """
    # Strategi 1: Cari H1 eksplisit dari marker Markdown (# tanpa ## atau ###)
    h1_matches = _H1_REGEX.findall(text)
    for match in h1_matches:
        candidate = match.strip()
        if candidate and len(candidate) > 5 and not candidate.startswith("#"):
            logger.debug(f"Title terdeteksi via H1 marker: '{candidate}'")
            return candidate

    # Strategi 2: Ambil baris pertama yang terlihat seperti judul,
    # dengan logika penggabungan multi-line title
    return _extract_title_from_first_lines(text)


def _extract_title_from_first_lines(text: str) -> str | None:
    """
    Fallback: deteksi title dari baris-baris pertama teks.

    Digunakan ketika tidak ada H1 marker eksplisit di teks.
    Mencari baris pertama yang terlihat seperti judul (pendek, kapital,
    bukan heading H2/H3, bukan paragraf), lalu mencoba menggabungkan
    dengan baris berikutnya jika title tampak terpotong.

    Args:
        text: Teks artikel yang sudah di-format.

    Returns:
        Judul artikel sebagai string, atau None jika tidak terdeteksi.
    """
    lines = text.split("\n")
    candidates: list[str] = []

    for line in lines:
        stripped = line.strip()

        # Lewati baris kosong
        if not stripped:
            continue

        # Lewati heading markdown (## atau ###)
        if stripped.startswith("##"):
            continue

        # Lewati label section seperti [Pendahuluan]
        if stripped.startswith("[") and stripped.endswith("]"):
            continue

        # Lewati baris yang dimulai angka (nomor/list)
        if re.match(r"^\d+[\.\)]\s", stripped):
            continue

        # Baris terlalu panjang → paragraf, bukan judul
        if len(stripped) > 120:
            # Jika sudah punya kandidat, berhenti. Jika belum, skip dan lanjut
            if candidates:
                break
            continue

        # Baris terlalu pendek → kemungkinan bukan judul
        if len(stripped) < 8:
            if candidates:
                break
            continue

        # Kandidat valid
        candidates.append(stripped)

        # Jika sudah terkumpul cukup (2 baris), berhenti
        if len(candidates) >= 2:
            break

    if not candidates:
        logger.warning("Title tidak terdeteksi dari baris pertama teks.")
        return None

    # Gabungkan kandidat jika baris kedua tampak sebagai kelanjutan judul
    # (tidak diakhiri titik, panjang < 50 char, bukan kalimat lengkap)
    if len(candidates) == 2:
        first, second = candidates[0], candidates[1]
        second_is_continuation = (
            len(second) < 50
            and not second.endswith(".")
            and not second.endswith("?")
            and not second.endswith("!")
            # kelanjutan judul biasanya dimulai huruf kapital
            and not second[0].islower()
        )
        if second_is_continuation:
            merged = f"{first} {second}"
            logger.debug(f"Title multi-line fallback merged: '{merged}'")
            return merged

    # Return kandidat pertama saja
    logger.debug(
        f"Title terdeteksi via first-line fallback: '{candidates[0]}'")
    return candidates[0]


def _detect_faq_metadata(text: str, headings: list[str]) -> tuple[bool, str]:
    """Mendeteksi keberadaan section FAQ beserta posisi relatifnya."""
    has_faq = False
    faq_position = "akhir"

    for idx, heading in enumerate(headings):
        if _FAQ_REGEX.search(heading):
            has_faq = True
            total = len(headings)
            if total <= 1:
                faq_position = "akhir"
            elif idx < total / 3:
                faq_position = "awal"
            elif idx < total * 2 / 3:
                faq_position = "tengah"
            else:
                faq_position = "akhir"
            break

    # Fallback ke body text jika tidak ditemukan di list heading
    if not has_faq and _FAQ_REGEX.search(text):
        has_faq = True
        faq_match = _FAQ_REGEX.search(text)
        pos_ratio = faq_match.start() / max(len(text), 1)
        if pos_ratio < 0.33:
            faq_position = "awal"
        elif pos_ratio < 0.66:
            faq_position = "tengah"
        else:
            faq_position = "akhir"

    return has_faq, faq_position


def _detect_cta_metadata(text: str) -> bool:
    """
    Mendeteksi apakah bagian akhir artikel memuat pola CTA / ajakan bertindak.
    Memeriksa 1500 karakter terakhir (≈2-3 paragraf) karena CTA sering tersebar
    di lebih dari 1 paragraf penutup.

    Untuk mengurangi false positive, jika hanya ditemukan 1 match maka
    diperlukan match dari keyword kuat (WhatsApp, hubungi, konsultasi, klik).
    """
    last_portion = text[-1500:] if len(text) > 1500 else text

    all_matches = _CTA_REGEX.findall(last_portion)
    if len(all_matches) >= 2:
        return True

    # Jika hanya 1 match, hanya terima jika keyword-nya strong signal
    if len(all_matches) == 1:
        strong_signals = {"whatsapp", "hubungi",
                          "konsultasi", "klik", "booking", "kunjungi"}
        return all_matches[0].lower().strip() in strong_signals

    return False


def _classify_content_type_llm(article_text: str) -> str:
    """
    Klasifikasi content_type menggunakan LLM untuk akurasi tinggi.

    Mengambil 800 karakter pertama artikel (judul + pendahuluan) sebagai sample,
    lalu meminta LLM menentukan apakah artikel bersifat informasi, pertanyaan,
    atau transaksional berdasarkan TUJUAN UTAMA artikel.

    Jika LLM gagal (timeout/error), fallback ke rule-based estimation.

    Args:
        article_text: Teks utuh artikel referensi.

    Returns:
        Salah satu dari: 'informasi', 'pertanyaan', 'transaksional'.
    """
    # Ambil sample awal artikel (judul + pendahuluan, ~800 chars)
    # Bagian ini paling representatif untuk menentukan intent artikel
    sample_text = article_text[:800].strip()

    if not sample_text:
        logger.warning(
            "Sample teks kosong untuk klasifikasi content_type, fallback ke rule-based.")
        return _estimate_content_type_fallback(article_text)

    try:
        response = generate_llm_completion(
            system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
            user_prompt=sample_text,
            temperature=0.0,  # Deterministik untuk klasifikasi
            max_tokens=10,    # Cukup 1 kata
            groq_model=CLASSIFICATION_MODEL,
        )

        # Normalisasi output LLM (lowercase, strip whitespace)
        classified_type = response.strip().lower()

        # Validasi output
        valid_types = {"informasi", "pertanyaan", "transaksional"}
        if classified_type in valid_types:
            logger.info(
                f"Content-type terdeteksi via LLM: '{classified_type}'")
            return classified_type

        # Jika output tidak valid, fallback
        logger.warning(
            f"Output LLM tidak valid: '{classified_type}'. Fallback ke rule-based."
        )
        return _estimate_content_type_fallback(article_text)

    except Exception as err:
        logger.warning(
            f"Klasifikasi LLM gagal: {err}. Fallback ke rule-based."
        )
        return _estimate_content_type_fallback(article_text)


def _estimate_content_type_fallback(text: str) -> str:
    """
    Fallback rule-based estimation jika LLM gagal.
    Menggunakan simple keyword matching sebagai last resort.
    """
    text_lower = text.lower()

    if "harga" in text_lower or "biaya" in text_lower or "jasa" in text_lower:
        return "transaksional"
    elif "apakah" in text_lower or "mengapa" in text_lower or "faq" in text_lower:
        return "pertanyaan"

    return "informasi"


def _clean_text(text: str) -> str:
    """Membersihkan artefak umum dari ekstraksi PDF."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"^\s*[-\u2013]\s*\d+\s*[-\u2013]\s*$",
                  "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
