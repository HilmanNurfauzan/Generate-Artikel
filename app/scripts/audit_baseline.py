"""
Script Audit Baseline — Kondisi Kualitas SEO Artikel Saat Ini (READ-ONLY).

Mengukur 4 indikator masalah pada artikel yang SUDAH ADA di draft_articles,
TANPA mengubah data apa pun:

1. STRUKTUR   : jumlah H1, lompatan level heading (H1 -> H3), heading kosong,
                bold-as-heading (baris **teks** yang menyamar sebagai heading).
2. KEMIRIPAN  : cosine similarity embedding + lexical 5-gram Jaccard antar
                artikel dalam grup keyword+brand yang sama.
3. DENSITY    : jumlah kemunculan exact keyword per artikel (flag jika berlebih).
4. JUDUL (H1) : H1 yang nyaris identik antar artikel segrup.

Jalankan dari root project:
    python -m app.scripts.audit_baseline

Output: console (ASCII-only, aman untuk cmd/PowerShell CP1252) dan file
laporan di logs/audit_baseline_<timestamp>.txt untuk perbandingan before/after.
"""
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app.core.supabase_client import supabase

# ─── Konstanta Threshold Audit ────────────────────────────────────────────────

# Cosine similarity di atas ini = artikel dianggap duplikat semantik
SEMANTIC_DUPLICATE_THRESHOLD = 0.90

# Cosine similarity di atas ini (tapi di bawah duplicate) = warning
SEMANTIC_WARNING_THRESHOLD = 0.85

# Jaccard 5-gram di atas ini = terlalu banyak kalimat tersalin verbatim
LEXICAL_OVERLAP_THRESHOLD = 0.20

# Kemunculan exact keyword di atas ini = indikasi keyword stuffing
MAX_KEYWORD_OCCURRENCES = 6

# Density (exact keyword / total kata) di atas ini = indikasi stuffing
MAX_KEYWORD_DENSITY_PCT = 1.5

# Jaccard kata antar H1 di atas ini = judul nyaris identik
TITLE_SIMILARITY_THRESHOLD = 0.70

# Ukuran shingle untuk deteksi overlap lexical antar artikel
SHINGLE_SIZE = 5

_HEADING_REGEX = re.compile(r"^(#{1,6})\s*(.*)$")
_BOLD_AS_HEADING_REGEX = re.compile(r"^\*\*[^*]+\*\*:?\s*$")


# ─── Analisis Struktur Heading ────────────────────────────────────────────────

def analyze_structure(markdown_text: str) -> dict:
    """
    Periksa hirarki heading sebuah artikel markdown.

    Return:
        Dict berisi h1_count, level_jumps, empty_headings,
        bold_as_heading_count, h1_titles, dan is_valid.
    """
    h1_titles: list[str] = []
    level_jumps: list[str] = []
    empty_headings = 0
    bold_as_heading_count = 0
    previous_level = 0

    for line in markdown_text.splitlines():
        stripped = line.strip()

        if _BOLD_AS_HEADING_REGEX.match(stripped):
            bold_as_heading_count += 1
            continue

        match = _HEADING_REGEX.match(stripped)
        if not match:
            continue

        level = len(match.group(1))
        heading_text = match.group(2).strip()

        if not heading_text:
            empty_headings += 1
            continue

        if level == 1:
            h1_titles.append(heading_text)

        # Lompatan level: heading boleh turun bebas, tapi naik maksimal +1
        # (H1 -> H3 tanpa H2 di antaranya = struktur cacat)
        if previous_level and level > previous_level + 1:
            level_jumps.append(
                f"H{previous_level} -> H{level} ('{heading_text[:50]}')"
            )
        previous_level = level

    is_valid = (
        len(h1_titles) == 1
        and not level_jumps
        and empty_headings == 0
    )

    return {
        "h1_count": len(h1_titles),
        "h1_titles": h1_titles,
        "level_jumps": level_jumps,
        "empty_headings": empty_headings,
        "bold_as_heading_count": bold_as_heading_count,
        "is_valid": is_valid,
    }


# ─── Analisis Keyword Density ─────────────────────────────────────────────────

def analyze_keyword_density(markdown_text: str, keyword: str) -> dict:
    """
    Hitung kemunculan exact keyword (case-insensitive, word boundary)
    terhadap total kata artikel.
    """
    total_words = len(re.findall(r"\S+", markdown_text))

    if not keyword.strip():
        return {"occurrences": 0, "total_words": total_words,
                "density_pct": 0.0, "is_stuffing": False}

    keyword_pattern = re.compile(
        r"\b" + re.escape(keyword.strip()) + r"\b", re.IGNORECASE
    )
    occurrences = len(keyword_pattern.findall(markdown_text))
    density_pct = (occurrences / total_words * 100) if total_words else 0.0

    is_stuffing = (
        occurrences > MAX_KEYWORD_OCCURRENCES
        or density_pct > MAX_KEYWORD_DENSITY_PCT
    )

    return {
        "occurrences": occurrences,
        "total_words": total_words,
        "density_pct": round(density_pct, 2),
        "is_stuffing": is_stuffing,
    }


# ─── Analisis Kemiripan Antar Artikel ─────────────────────────────────────────

def _tokenize_words(text: str) -> list[str]:
    """Tokenisasi sederhana: kata lowercase alfanumerik."""
    return re.findall(r"[a-z0-9]+", text.lower())


def lexical_jaccard(text_a: str, text_b: str, shingle_size: int = SHINGLE_SIZE) -> float:
    """
    Jaccard similarity atas shingle N-kata — mendeteksi kalimat yang
    tersalin verbatim antar artikel (embedding tidak menangkap ini).
    """
    words_a = _tokenize_words(text_a)
    words_b = _tokenize_words(text_b)

    shingles_a = {
        " ".join(words_a[i:i + shingle_size])
        for i in range(max(0, len(words_a) - shingle_size + 1))
    }
    shingles_b = {
        " ".join(words_b[i:i + shingle_size])
        for i in range(max(0, len(words_b) - shingle_size + 1))
    }

    if not shingles_a or not shingles_b:
        return 0.0

    intersection = len(shingles_a & shingles_b)
    union = len(shingles_a | shingles_b)
    return intersection / union


def title_word_jaccard(title_a: str, title_b: str) -> float:
    """Jaccard kata antar dua judul H1 — deteksi judul nyaris identik."""
    words_a = set(_tokenize_words(title_a))
    words_b = set(_tokenize_words(title_b))

    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def compute_semantic_similarities(contents: list[str]) -> list[list[float]]:
    """
    Matriks cosine similarity antar artikel menggunakan model embedder
    yang sama dengan pipeline (tidak load model baru ke memory).
    """
    # Import di sini agar audit struktur/density tetap jalan
    # meskipun model embedding gagal dimuat
    from app.services.embedder import model
    import numpy as np

    embeddings = model.encode(contents)
    embeddings = np.asarray(embeddings, dtype=float)

    # Normalisasi L2 agar dot product = cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalized = embeddings / norms

    return (normalized @ normalized.T).tolist()


# ─── Report Builder ───────────────────────────────────────────────────────────

def run_audit() -> str:
    """
    Jalankan seluruh audit dan kembalikan laporan sebagai string ASCII.
    """
    response = (
        supabase.table("draft_articles")
        .select("id, keyword, brand, draft_content, status, created_at")
        .order("created_at")
        .execute()
    )
    articles = [
        row for row in (response.data or [])
        if (row.get("draft_content") or "").strip()
    ]

    lines: list[str] = []
    lines.append("=" * 72)
    lines.append("AUDIT BASELINE - KUALITAS SEO ARTIKEL (READ-ONLY)")
    lines.append(f"Waktu     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Artikel   : {len(articles)} (dengan konten non-kosong)")
    lines.append("=" * 72)

    if not articles:
        lines.append("Tidak ada artikel di draft_articles. Audit selesai.")
        return "\n".join(lines)

    # ─── Bagian 1 & 3: Struktur + Density per artikel ────────────────────
    structure_violations = 0
    stuffing_violations = 0

    lines.append("")
    lines.append("-" * 72)
    lines.append("[1] STRUKTUR HEADING & [3] KEYWORD DENSITY (per artikel)")
    lines.append("-" * 72)

    for article in articles:
        structure = analyze_structure(article["draft_content"])
        density = analyze_keyword_density(
            article["draft_content"], article.get("keyword") or ""
        )
        article["_structure"] = structure
        article["_density"] = density

        problems: list[str] = []
        if structure["h1_count"] != 1:
            problems.append(f"H1 count = {structure['h1_count']} (harus 1)")
        for jump in structure["level_jumps"]:
            problems.append(f"Lompatan level: {jump}")
        if structure["empty_headings"]:
            problems.append(f"{structure['empty_headings']} heading kosong")
        if structure["bold_as_heading_count"]:
            problems.append(
                f"{structure['bold_as_heading_count']} baris bold-as-heading (info)"
            )
        if density["is_stuffing"]:
            problems.append(
                f"Keyword stuffing: {density['occurrences']}x "
                f"({density['density_pct']}% density)"
            )

        if not structure["is_valid"]:
            structure_violations += 1
        if density["is_stuffing"]:
            stuffing_violations += 1

        status_flag = "BERMASALAH" if problems else "OK"
        lines.append(
            f"  [{status_flag}] id={article['id']} | "
            f"keyword='{article.get('keyword', '')}' | "
            f"brand='{article.get('brand', '')}' | status={article.get('status', '')}"
        )
        lines.append(
            f"      H1={structure['h1_count']}, "
            f"keyword {density['occurrences']}x / {density['total_words']} kata "
            f"({density['density_pct']}%)"
        )
        for problem in problems:
            lines.append(f"      !! {problem}")

    # ─── Bagian 2 & 4: Kemiripan antar artikel segrup ────────────────────
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for article in articles:
        key = (article.get("keyword") or "", article.get("brand") or "")
        groups[key].append(article)

    multi_groups = {k: v for k, v in groups.items() if len(v) >= 2}

    lines.append("")
    lines.append("-" * 72)
    lines.append(
        "[2] KEMIRIPAN KONTEN & [4] KEMIRIPAN JUDUL (per grup keyword)")
    lines.append(f"    Grup dengan 2+ artikel: {len(multi_groups)}")
    lines.append("-" * 72)

    semantic_duplicates = 0
    lexical_duplicates = 0
    title_duplicates = 0
    semantic_available = True

    for (keyword, brand), group_articles in multi_groups.items():
        lines.append("")
        lines.append(
            f"  GRUP keyword='{keyword}' brand='{brand}' "
            f"({len(group_articles)} artikel)"
        )

        contents = [a["draft_content"] for a in group_articles]

        semantic_matrix: list[list[float]] | None = None
        if semantic_available:
            try:
                semantic_matrix = compute_semantic_similarities(contents)
            except Exception as err:
                semantic_available = False
                lines.append(
                    f"    (embedding tidak tersedia, semantic check dilewati: {err})"
                )

        for i in range(len(group_articles)):
            for j in range(i + 1, len(group_articles)):
                id_a = group_articles[i]["id"]
                id_b = group_articles[j]["id"]

                pair_flags: list[str] = []

                # Semantic cosine
                if semantic_matrix is not None:
                    cosine = semantic_matrix[i][j]
                    if cosine > SEMANTIC_DUPLICATE_THRESHOLD:
                        pair_flags.append(
                            f"DUPLIKAT SEMANTIK (cosine={cosine:.3f})")
                        semantic_duplicates += 1
                    elif cosine > SEMANTIC_WARNING_THRESHOLD:
                        pair_flags.append(
                            f"warning semantik (cosine={cosine:.3f})")
                    cosine_display = f"cosine={cosine:.3f}"
                else:
                    cosine_display = "cosine=n/a"

                # Lexical shingle overlap
                jaccard = lexical_jaccard(contents[i], contents[j])
                if jaccard > LEXICAL_OVERLAP_THRESHOLD:
                    pair_flags.append(
                        f"OVERLAP VERBATIM (jaccard={jaccard:.3f})")
                    lexical_duplicates += 1

                # Kemiripan H1
                titles_a = group_articles[i]["_structure"]["h1_titles"]
                titles_b = group_articles[j]["_structure"]["h1_titles"]
                if titles_a and titles_b:
                    title_sim = title_word_jaccard(titles_a[0], titles_b[0])
                    if title_sim > TITLE_SIMILARITY_THRESHOLD:
                        pair_flags.append(
                            f"JUDUL MIRIP (jaccard={title_sim:.2f})")
                        title_duplicates += 1
                    title_display = f"judul={title_sim:.2f}"
                else:
                    title_display = "judul=n/a"

                flag_display = " | ".join(pair_flags) if pair_flags else "ok"
                lines.append(
                    f"    pasangan {id_a} vs {id_b}: {cosine_display}, "
                    f"lexical={jaccard:.3f}, {title_display} -> {flag_display}"
                )

    # ─── Ringkasan Akhir ─────────────────────────────────────────────────
    lines.append("")
    lines.append("=" * 72)
    lines.append("RINGKASAN BASELINE")
    lines.append("=" * 72)
    lines.append(f"  Total artikel dianalisis        : {len(articles)}")
    lines.append(f"  Artikel struktur BERMASALAH     : {structure_violations}")
    lines.append(f"  Artikel indikasi stuffing       : {stuffing_violations}")
    lines.append(f"  Pasangan DUPLIKAT semantik      : {semantic_duplicates}")
    lines.append(f"  Pasangan overlap verbatim       : {lexical_duplicates}")
    lines.append(f"  Pasangan judul nyaris identik   : {title_duplicates}")
    lines.append("")
    lines.append(
        "  Simpan laporan ini. Setelah perbaikan pipeline diimplementasi,")
    lines.append(
        "  jalankan ulang script yang sama dan bandingkan angka-angkanya.")

    return "\n".join(lines)


def main() -> None:
    """Entry point: jalankan audit, cetak ke console, simpan ke logs/."""
    # Console Windows default CP1252 bisa crash saat konten DB mengandung
    # karakter unicode -> paksa stdout ke UTF-8 dengan fallback replace
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    report = run_audit()

    print(report)

    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = logs_dir / f"audit_baseline_{timestamp}.txt"
    report_path.write_text(report, encoding="utf-8")

    print(f"\nLaporan tersimpan di: {report_path}")


if __name__ == "__main__":
    sys.exit(main())
