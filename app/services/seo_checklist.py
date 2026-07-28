import re


# Batas optimal keyword density menurut best practice SEO 2024-2026:
# < 0.5% → keyword kurang relevan di mata search engine
# > 1.0% → risiko dianggap keyword stuffing oleh Google
KEYWORD_DENSITY_MIN = 0.5
KEYWORD_DENSITY_MAX = 1.0

# Standar minimal heading H2 per artikel SEO agar struktur terindeks rapi
MIN_H2_COUNT = 3

# Range jumlah kata ideal untuk artikel SEO informasional/transaksional.
# Diselaraskan dengan instruksi prompt generator (800-1200 kata) agar
# artikel yang lolos validasi memang sesuai target panjang yang diminta LLM.
WORD_COUNT_MIN = 800
WORD_COUNT_MAX = 1200


def score_seo(draft: str, primary_keyword: str) -> dict:
    """
    Menghitung skor SEO dari draft artikel Markdown berdasarkan beberapa
    metrik standar yang umum digunakan di industri content marketing.

    Args:
        draft: Teks artikel dalam format Markdown.
        primary_keyword: Keyword SEO utama yang ditargetkan.

    Returns:
        Dictionary berisi hasil pengecekan setiap metrik SEO.
    """
    lower_draft = draft.lower()
    keyword = primary_keyword.lower()

    word_count = len(draft.split())
    first_100_words = " ".join(draft.split()[:100]).lower()
    h1_match = re.search(r"^#\s+(.+)", draft, re.MULTILINE)
    h2_count = len(re.findall(r"^##\s+.+", draft, re.MULTILINE))

    # Menggunakan word boundary agar keyword dihitung sebagai kata utuh,
    # bukan substring — misal "slo" tidak ikut terhitung dalam kata "oslo"
    keyword_count = len(re.findall(
        r"\b" + re.escape(keyword) + r"\b", lower_draft))
    keyword_density = round(keyword_count / max(word_count, 1) * 100, 2)

    return {
        "keyword_in_h1": bool(h1_match and keyword in h1_match.group(1).lower()),
        "keyword_in_first_100_words": keyword in first_100_words,
        "h2_count": h2_count,
        "h2_sufficient": h2_count >= MIN_H2_COUNT,
        "word_count": word_count,
        "word_count_ok": WORD_COUNT_MIN <= word_count <= WORD_COUNT_MAX,
        "keyword_density_percent": keyword_density,
        "keyword_density_ok": KEYWORD_DENSITY_MIN <= keyword_density <= KEYWORD_DENSITY_MAX,
    }
