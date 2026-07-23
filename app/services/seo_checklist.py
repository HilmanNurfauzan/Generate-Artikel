import re

def score_seo(draft: str, primary_keyword: str) -> dict:
    lower_draft = draft.lower()
    keyword = primary_keyword.lower()

    first_100_words = " ".join(draft.split()[:100]).lower()
    h1_match = re.search(r"^#\s+(.+)", draft, re.MULTILINE)
    h2_count = len(re.findall(r"^##\s+.+", draft, re.MULTILINE))
    word_count = len(draft.split())

    # Menggunakan \b (word boundary) agar keyword dicari sebagai kata utuh,
    # bukan substring — misal "slo" tidak ikut terhitung dalam "keslo" atau "oslo"
    keyword_count = len(re.findall(r'\b' + re.escape(keyword) + r'\b', lower_draft))
    keyword_density = round(keyword_count / max(word_count, 1) * 100, 2)


    return {
        "keyword_in_h1": bool(h1_match and keyword in h1_match.group(1).lower()),
        "keyword_in_first_100_words": keyword in first_100_words,
        "h2_count": h2_count,
        "h2_sufficient": h2_count >= 3,
        "word_count": word_count,
        "word_count_ok": 800 <= word_count <= 1500,
        # Optimal SEO keyword density: 0.5% - 2.0%
        # < 0.5% → keyword kurang relevan
        # > 2.0% → risiko keyword stuffing spam dari Google
        "keyword_density_percent": keyword_density,
        "keyword_density_ok": 0.5 <= keyword_density <= 2.0,
    }