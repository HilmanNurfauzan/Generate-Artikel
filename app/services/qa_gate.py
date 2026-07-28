"""
QA Gate — Fase 3 SEO Quality Pipeline

Evaluasi kualitas artikel sebelum disimpan ke database.
Mendeteksi masalah:
1. Cosine similarity terlalu tinggi vs artikel segrup brand+keyword.
2. Keyword density terlalu tinggi (stuffing).
3. H1 terlalu mirip dengan saudara segrup (word-jaccard).

Menggunakan model embedding dari app.services.embedder yang sudah dimuat
(tidak load model baru).
"""

import re
import logging

import numpy as np

logger = logging.getLogger("qa_gate")

# ─── Threshold Constants (selaras dengan audit_baseline.py) ──────────────────

COSINE_REJECT = 0.90       # Cosine similarity > ini → perlu divergensi
MAX_KEYWORD_OCCURRENCES = 6  # Exact keyword lebih dari ini → stuffing
MAX_DENSITY_PCT = 1.5      # Density (%) lebih dari ini → stuffing
TITLE_JACCARD_MAX = 0.70   # Word-jaccard H1 > ini → judul kembar

# ─── Regex helpers ───────────────────────────────────────────────────────────

_H1_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)

# Pola kontak placeholder/fiktif yang menandakan LLM mengarang data kontak
# (mis. '0812-XXXX-XXXX', '[nomor telepon]', '08xx'). Data seperti ini
# DILARANG lolos ke artikel klien.
_PLACEHOLDER_CONTACT_REGEX = re.compile(
    r"(x{3,}|08x{2}|\[nomor[^\]]*\]|\[alamat[^\]]*\]|\[website[^\]]*\])",
    re.IGNORECASE,
)

# Karakter penutup yang sah mengikuti tanda baca akhir kalimat
# (mis. kutipan atau kurung setelah titik).
_TAIL_CLOSING_CHARS = "\"'”’)]*_`"


def evaluate_article_quality(
    markdown: str,
    sibling_markdowns: list[str],
    keyword: str,
) -> dict:
    """
    Evaluasi kualitas artikel terhadap saudara segrup brand+keyword.

    Args:
        markdown:           Markdown artikel yang akan dievaluasi.
        sibling_markdowns:  List markdown artikel lain di grup yang sama
                            (brand+keyword). Kosong untuk artikel base.
        keyword:            Primary keyword (exact match, case-insensitive).

    Returns:
        Dict berisi:
        - "pass": bool — True jika lolos semua threshold.
        - "max_cosine": float — Nilai cosine similarity tertinggi vs siblings.
        - "keyword_count": int — Jumlah exact keyword occurrences.
        - "keyword_density_pct": float — Density keyword (%).
        - "max_title_jaccard": float — Word-jaccard tertinggi H1 vs siblings.
        - "flags": list[str] — Alasan flag (kosong jika lolos semua).
    """
    flags: list[str] = []

    # ─── 1. Keyword Density ───────────────────────────────────────────────
    kw_count, kw_density = _compute_keyword_density(markdown, keyword)
    if kw_count > MAX_KEYWORD_OCCURRENCES:
        flags.append(
            f"keyword_stuffing: {kw_count} occurrences "
            f"(max {MAX_KEYWORD_OCCURRENCES})"
        )
    if kw_density > MAX_DENSITY_PCT:
        flags.append(
            f"keyword_density: {kw_density:.2f}% "
            f"(max {MAX_DENSITY_PCT}%)"
        )

    # ─── 2. Cosine Similarity vs siblings ─────────────────────────────────
    max_cosine = 0.0
    if sibling_markdowns:
        max_cosine = _compute_max_cosine(markdown, sibling_markdowns)
        if max_cosine > COSINE_REJECT:
            flags.append(
                f"high_cosine_similarity: {max_cosine:.3f} "
                f"(threshold {COSINE_REJECT})"
            )

    # ─── 3. Title Jaccard vs siblings ─────────────────────────────────────
    max_title_jaccard = 0.0
    current_h1 = extract_h1(markdown)
    if current_h1 and sibling_markdowns:
        sibling_h1s = [extract_h1(s) for s in sibling_markdowns]
        sibling_h1s = [h for h in sibling_h1s if h]
        if sibling_h1s:
            max_title_jaccard = max(
                word_jaccard(current_h1, sh) for sh in sibling_h1s
            )
            if max_title_jaccard > TITLE_JACCARD_MAX:
                flags.append(
                    f"duplicate_title: jaccard {max_title_jaccard:.2f} "
                    f"(threshold {TITLE_JACCARD_MAX})"
                )

    # ─── 4. Kontak placeholder/fiktif ─────────────────────────────────────
    placeholder_match = _PLACEHOLDER_CONTACT_REGEX.search(markdown)
    if placeholder_match:
        flags.append(
            f"placeholder_contact: '{placeholder_match.group(0)}' "
            f"(indikasi data kontak karangan LLM)"
        )

    is_pass = len(flags) == 0

    result = {
        "pass": is_pass,
        "max_cosine": round(max_cosine, 4),
        "keyword_count": kw_count,
        "keyword_density_pct": round(kw_density, 2),
        "max_title_jaccard": round(max_title_jaccard, 4),
        "flags": flags,
    }

    if flags:
        logger.warning(
            f"QA gate FLAGGED (keyword='{keyword}'): {flags}"
        )
    else:
        logger.info(
            f"QA gate PASSED (keyword='{keyword}'): "
            f"cosine={max_cosine:.3f}, kw_count={kw_count}, "
            f"density={kw_density:.2f}%, title_jaccard={max_title_jaccard:.2f}"
        )

    return result


# ─── Internal Helpers ─────────────────────────────────────────────────────────

def _compute_keyword_density(markdown: str, keyword: str) -> tuple[int, float]:
    """
    Hitung exact keyword occurrences dan density (%).

    Args:
        markdown: Konten markdown.
        keyword:  Keyword exact match (word boundary, case-insensitive).

    Returns:
        (count, density_percent)
    """
    if not keyword or not markdown:
        return 0, 0.0

    # Word boundary match, case-insensitive
    pattern = re.compile(
        r"\b" + re.escape(keyword) + r"\b",
        re.IGNORECASE,
    )
    count = len(pattern.findall(markdown))

    # Hitung total kata di markdown (skip heading markers)
    words = markdown.split()
    total_words = len(words)

    if total_words == 0:
        return count, 0.0

    # A3 (Opsi 1): rumus disamakan dengan audit_baseline.py agar perbandingan
    # before/after apple-to-apple — TANPA pengali jumlah kata keyword.
    density = count / total_words * 100

    return count, density


def _compute_max_cosine(
    markdown: str,
    sibling_markdowns: list[str],
) -> float:
    """
    Hitung cosine similarity tertinggi antara markdown dan sibling_markdowns.

    Menggunakan model embedding dari app.services.embedder (sudah dimuat).
    """
    try:
        from app.services.embedder import model as embedding_model

        # Encode semua sekaligus untuk efisiensi
        all_texts = [markdown] + sibling_markdowns
        embeddings = embedding_model.encode(all_texts)

        # Cosine similarity antara artikel target (idx 0) dan setiap sibling
        target_emb = embeddings[0]
        max_sim = 0.0

        for i in range(1, len(embeddings)):
            sim = _cosine_similarity(target_emb, embeddings[i])
            max_sim = max(max_sim, sim)

        return max_sim

    except Exception as err:
        logger.warning(f"Gagal hitung cosine similarity: {err}")
        return 0.0


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Hitung cosine similarity antara dua vektor."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def extract_h1(markdown_text: str) -> str:
    """
    Ekstrak teks H1 pertama dari markdown.

    Helper publik — dipakai juga oleh variation_engine, batch_runner, dan
    article_ingester sebagai satu-satunya sumber ekstraksi H1 (A6).
    """
    match = _H1_RE.search(markdown_text)
    return match.group(1).strip() if match else ""


def word_jaccard(text_a: str, text_b: str) -> float:
    """
    Hitung word-level Jaccard similarity antara dua string.

    Helper publik — satu sumber untuk perbandingan kemiripan judul (A6).
    """
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    intersection = words_a & words_b
    union = words_a | words_b
    return len(intersection) / len(union)


def is_tail_truncated(markdown_text: str) -> bool:
    """
    Deteksi deterministik artikel yang terpotong kehabisan token.

    Memeriksa paragraf konten terakhir (non-heading): jika tidak diakhiri
    tanda baca akhir kalimat (. ! ?), artikel dianggap terpotong — gejala
    khas output LLM yang menabrak max_tokens sebelum sempat menulis penutup.

    Dipanggil SEBELUM CTA verbatim ditempelkan, agar CTA tempelan tidak
    menutupi ekor artikel yang buntung.
    """
    if not markdown_text or not markdown_text.strip():
        return True

    paragraphs = [p.strip() for p in markdown_text.split("\n\n") if p.strip()]

    # Cari paragraf konten terakhir (heading dilewati)
    last_content = None
    for paragraph in reversed(paragraphs):
        if not paragraph.startswith("#"):
            last_content = paragraph
            break

    if last_content is None:
        # Hanya heading tanpa isi = jelas tidak utuh
        return True

    last_line = last_content.splitlines()[-1].strip()

    # Baris akhir berisi URL/link kontak (umum pada CTA) dianggap utuh
    if re.search(r"(https?://|www\.|wa\.me/)", last_line, re.IGNORECASE):
        return False

    # Buang karakter penutup sah (kutipan/kurung/penanda bold) dari ujung
    trimmed = last_line.rstrip(_TAIL_CLOSING_CHARS).rstrip()

    if not trimmed:
        return True

    return trimmed[-1] not in ".!?"
