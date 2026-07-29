"""
Markdown Structural Linter — Fase 1 SEO Quality Pipeline

Fungsi pure deterministik (tanpa LLM) yang memperbaiki struktur heading
artikel markdown agar konsisten dan valid:

1. Tepat 1 H1: H1 pertama dipertahankan, H1 berikutnya diturunkan ke H2.
2. Tanpa lompatan level naik: heading yang naik lebih dari +1 level
   (mis. H1 → H3) dinormalkan ke level_sebelumnya + 1.
3. Heading kosong (## tanpa teks) dibuang.
4. Baris non-heading tidak disentuh.
5. Code block (```) dilewati agar isi contoh kode tidak ikut diubah.
"""

import re
import logging

logger = logging.getLogger("markdown_linter")

# Regex heading: mencocokkan baris yang dimulai dengan 1-6 '#' diikuti spasi
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")

# Regex code fence: mencocokkan baris pembuka/penutup code block
_CODE_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


def lint_markdown(markdown_text: str) -> str:
    """
    Perbaiki struktur heading pada markdown secara deterministik.

    Aturan:
    - Tepat 1 H1 (H1 pertama dipertahankan, duplikat diturunkan ke H2).
    - Heading tidak boleh melompat lebih dari +1 level (H1→H3 tidak boleh,
      harus H1→H2).
    - Heading kosong (hanya '#' tanpa teks) dibuang.
    - Baris di dalam code block (```) tidak diubah.
    - Baris non-heading tidak disentuh sama sekali.

    Args:
        markdown_text: Konten markdown mentah dari LLM.

    Returns:
        Markdown yang sudah diperbaiki strukturnya.
    """
    if not markdown_text:
        return markdown_text

    lines = markdown_text.split("\n")
    output_lines: list[str] = []
    h1_found = False        # Apakah H1 pertama sudah ditemukan
    last_level = 0          # Level heading terakhir yang valid (0 = belum ada)
    in_code_block = False   # Apakah sedang di dalam code block
    fixes_applied = 0       # Counter untuk logging

    for line in lines:
        # ─── Deteksi code fence ───────────────────────────────────────
        fence_match = _CODE_FENCE_RE.match(line.strip())
        if fence_match:
            in_code_block = not in_code_block
            output_lines.append(line)
            continue

        # Di dalam code block → jangan sentuh
        if in_code_block:
            output_lines.append(line)
            continue

        # ─── Proses heading ───────────────────────────────────────────
        heading_match = _HEADING_RE.match(line)
        if not heading_match:
            # Baris non-heading → langsung masuk tanpa perubahan
            output_lines.append(line)
            continue

        hashes = heading_match.group(1)
        heading_text = heading_match.group(2).strip()
        original_level = len(hashes)

        # Aturan: heading kosong → buang
        if not heading_text:
            fixes_applied += 1
            logger.debug("Heading kosong dibuang (line dihapus)")
            continue

        level = original_level

        # Aturan: tepat 1 H1
        if level == 1:
            if h1_found:
                # H1 duplikat → turunkan ke H2
                level = 2
                fixes_applied += 1
                logger.debug(
                    f"H1 duplikat diturunkan ke H2: '{heading_text[:50]}'"
                )
            else:
                h1_found = True

        # Aturan: tidak boleh lompat naik lebih dari +1 level
        # Contoh: jika last_level=1 (H1), maka heading berikutnya max H2
        if last_level > 0 and level > last_level + 1:
            corrected_level = last_level + 1
            fixes_applied += 1
            logger.debug(
                f"Heading H{level} dinormalkan ke H{corrected_level}: "
                f"'{heading_text[:50]}' (setelah H{last_level})"
            )
            level = corrected_level

        # Batasi level ke 1-6 (standar Markdown)
        level = min(level, 6)

        last_level = level
        output_lines.append(f"{'#' * level} {heading_text}")

    if fixes_applied > 0:
        logger.info(f"Markdown linter: {fixes_applied} perbaikan diterapkan")

    return "\n".join(output_lines)


def strip_markdown_tables(markdown_text: str) -> str:
    """
    Hapus semua Markdown table dari output secara deterministik.

    Prompt hanya MENGARAHKAN LLM untuk tidak membuat tabel;
    fungsi ini yang MENJAMIN tidak ada tabel di output final.
    Prinsip: 'prompt untuk mengarahkan, kode untuk menjamin'.

    Baris yang dikenali sebagai tabel:
    - Baris yang dimulai dan mengandung pipe (|) — data row
    - Baris separator tabel (|---|---|)

    Args:
        markdown_text: Konten markdown yang mungkin mengandung tabel.

    Returns:
        Markdown yang sudah bersih dari tabel.
    """
    if not markdown_text:
        return markdown_text

    lines = markdown_text.split("\n")
    cleaned: list[str] = []
    table_removed = False

    for line in lines:
        stripped = line.strip()
        # Deteksi baris tabel Markdown: | col1 | col2 | atau |---|---|
        if stripped.startswith("|") and "|" in stripped[1:]:
            table_removed = True
            continue
        cleaned.append(line)

    if table_removed:
        logger.info("Tabel Markdown terdeteksi dan dihapus dari output")

    # Bersihkan blank lines berlebih yang tersisa setelah tabel dihapus
    result = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned))
    return result

