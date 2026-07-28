import re
import logging
from sentence_transformers import SentenceTransformer
from app.core.supabase_client import supabase

logger = logging.getLogger("embedder")

# Model embedding multilingual (384-dimensi) yang mendukung Bahasa Indonesia.
# Upgrade dari all-MiniLM-L6-v2 (English-only) agar RAG retrieval lebih presisi
# untuk istilah dan konteks Bahasa Indonesia.
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# Regex untuk mendeteksi Markdown Headings H2 dan H3 secara eksplisit
H2_H3_REGEX = re.compile(r"^(#{2,3}\s+.+)$", re.MULTILINE)

# Regex untuk mendeteksi numbered list item (bukan heading).
# Match: "1. ", "2) ", "15. " — angka 1-2 digit + titik/paren + spasi
# TIDAK match: "10 Penyebab AC Tidak Dingin" (angka + spasi, tanpa titik/paren)
_NUMBERED_LIST_REGEX = re.compile(r"^\d{1,2}[\.\)]\s")

# Nama section yang dikenal — tidak boleh di-merge sebagai fragment heading
KNOWN_SECTIONS = frozenset(
    {"kesimpulan", "penutup", "pendahuluan", "faq", "ringkasan"})


def clean_pdf_text(text: str) -> str:
    """
    Merapikan hasil ekstraksi teks dari PDF secara pintar.

    Tahapan:
    1. Gabungkan baris orphan ke baris sebelumnya dengan strategi 2-tier:
       - Orphan sangat pendek (< 10 char): merge tanpa syarat
       - Orphan pendek (10-20 char): merge hanya jika baris sebelumnya terpotong
    2. Deteksi heading vs paragraf dengan filter ketat.
    3. Tandai heading pertama sebagai H1, baris pendek setelah H1 sebagai
       kelanjutan judul (skip), sisanya sebagai H2.
    """
    raw_lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not raw_lines:
        return ""

    # --- Tahap 1: Gabungkan baris orphan ---
    # Kata di akhir baris yang menandakan frasa terpotong
    TRUNCATION_TAILS = (
        "yang", "dan", "atau", "untuk", "di", "ke", "dari", "dalam",
        "dengan", "pada", "oleh", "serta", "maupun", "seperti",
        "sangat", "lebih", "tidak", "paling", "akan", "telah",
        "secara", "antara", "terhadap", "melalui", "tentang",
    )

    merged_lines: list[str] = []
    for line in raw_lines:
        if not merged_lines:
            merged_lines.append(line)
            continue

        # Jangan merge jika baris ini adalah nama section yang dikenal
        if line.lower().strip() in KNOWN_SECTIONS:
            merged_lines.append(line)
            continue

        prev_line = merged_lines[-1]
        prev_last_word = prev_line.rstrip().rsplit(
            None, 1)[-1].lower() if prev_line.strip() else ""

        # Tier 1: Orphan sangat pendek (< 10 char) → merge tanpa syarat
        # Contoh: "Jepang", "Penting?", "Praktis?" → pasti kelanjutan baris sebelumnya
        is_very_short_orphan = (
            len(line) < 10
            and not line.endswith(".")
            and not line.startswith(("•", "-", "*", "#"))
        )

        # Tier 2: Orphan pendek (10-20 char) → merge hanya jika baris sebelumnya terpotong
        # Contoh: "Pelajar Jepang" setelah baris yang diakhiri "untuk" atau "Visa"
        is_short_orphan = (
            10 <= len(line) < 20
            and not line.endswith(".")
            and not line.startswith(("•", "-", "*", "#"))
            and prev_last_word in TRUNCATION_TAILS
        )

        # Tier 3: Baris pendek setelah heading → merge sebagai kelanjutan heading
        # Contoh: "Bertambah Parah" setelah "## Segera Servis AC..."
        prev_is_heading = prev_line.strip().startswith("#")
        is_heading_continuation = (
            prev_is_heading
            and len(line) < 50
            and not line.endswith(".")
            and not line.startswith(("•", "-", "*", "#", "["))
            and (line[0].isupper() or (line and line[0].isdigit()))
        )

        if is_very_short_orphan or is_short_orphan or is_heading_continuation:
            merged_lines[-1] = prev_line + " " + line
        else:
            merged_lines.append(line)

    # --- Tahap 2: Deteksi heading vs paragraf ---
    # Frasa yang menandakan baris adalah kalimat paragraf (BUKAN heading)
    SENTENCE_SIGNALS = (
        "merupakan", "memerlukan", "digunakan", "memberikan",
        "menyebabkan", "membutuhkan", "membantu", "memperoleh",
        "antara lain", "diperlukan", "dibutuhkan",
        "anda perlu", "anda dapat", "anda bisa",
        "namun,", "selain itu,", "oleh karena", "apabila ",
        "menggunakan layanan", "kunjungi http",
        "salah satu penyebab", "yang masih sering",
        "jangan menunggu", "mengurus visa",
        "agar tidak salah",
    )

    # Akhiran yang menandakan kalimat/pengantar list (BUKAN heading)
    PARAGRAPH_ENDINGS = (".", ",", ";", ":")

    cleaned_lines: list[str] = []
    is_first_heading = True
    h1_just_marked = False
    # Track apakah ada paragraf sebelum heading pertama
    paragraph_before_heading = False

    for line in merged_lines:
        # Lewati jika sudah berupa markdown heading
        if line.startswith("#"):
            cleaned_lines.append(f"\n{line}\n")
            continue

        lower_line = line.lower()

        # Filter 1: Kalimat paragraf berdasarkan sinyal kata kerja/frasa
        is_sentence = any(signal in lower_line for signal in SENTENCE_SIGNALS)

        # Filter 2: Diakhiri titik, koma, titik koma, atau titik dua
        has_paragraph_ending = any(lower_line.endswith(end)
                                   for end in PARAGRAPH_ENDINGS)

        # Filter 3: Terlalu panjang (> 70 karakter) → hampir pasti paragraf
        is_too_long = len(line) > 70

        if is_sentence or has_paragraph_ending or is_too_long:
            cleaned_lines.append(line)
            h1_just_marked = False
            # Jika belum ada heading, tandai bahwa ada paragraf sebelum heading
            if is_first_heading:
                paragraph_before_heading = True
            continue

        # Setelah H1 baru saja ditandai, cek apakah baris ini kelanjutan judul
        if h1_just_marked and len(line) < 50:
            question_starters = ("mengapa", "apa ", "kapan",
                                 "bagaimana", "berapa", "siapa", "kenapa")
            if not any(lower_line.startswith(q) for q in question_starters):
                # Baris ini kelanjutan judul → MERGE ke H1 sebelumnya
                # Cari baris H1 terakhir di cleaned_lines dan gabungkan
                for j in range(len(cleaned_lines) - 1, -1, -1):
                    prev = cleaned_lines[j].strip()
                    if prev.startswith("# ") and not prev.startswith("## "):
                        # Gabungkan: hapus markdown, gabung teks, re-wrap sebagai H1
                        prev_title = prev.replace("# ", "").strip()
                        merged_title = f"{prev_title} {line.strip()}"
                        cleaned_lines[j] = f"\n# {merged_title}\n"
                        logger.debug(
                            f"Title multi-line merged: '{merged_title}'")
                        break
                continue
            # Jika diawali kata tanya, ini H2 baru — lanjut ke deteksi heading
            h1_just_marked = False

        # Kriteria heading ketat:
        # Panjang 15-70 karakter setelah merge
        # Diawali huruf kapital ATAU angka (untuk title seperti "10 Penyebab...")
        # Exclude: numbered list item seperti "1. Menjamin Keselamatan" (bukan heading)
        is_numbered_list = bool(_NUMBERED_LIST_REGEX.match(line))

        is_heading = (
            15 <= len(line) <= 70
            and (line[0].isupper() or line[0].isdigit())
            and not is_numbered_list
        )

        # Khusus: nama section yang dikenal selalu dianggap heading (walaupun pendek)
        if line.lower().strip() in KNOWN_SECTIONS:
            is_heading = True

        if is_heading:
            if is_first_heading and not paragraph_before_heading:
                # Hanya tandai sebagai H1 jika BELUM ada paragraf sebelumnya
                # (jika sudah ada paragraf, heading ini adalah H2, bukan judul)
                cleaned_lines.append(f"\n# {line}\n")
                is_first_heading = False
                h1_just_marked = True
            else:
                cleaned_lines.append(f"\n## {line}\n")
                is_first_heading = False
                # H2 sudah ditemukan → matikan mode H1 fragment tracking
                h1_just_marked = False
        else:
            cleaned_lines.append(line)

    return _merge_split_headings("\n".join(cleaned_lines))


def _merge_split_headings(text: str) -> str:
    """
    Tahap 3 — Smart Heading Merger (Perbaikan PDF Line Break).

    Menggabungkan heading berurutan yang terbelah akibat line break di PDF.
    Contoh masalah: "## Mengapa Perawatan Kaki-Kaki" diikuti "## Sangat Penting?"
    seharusnya menjadi satu heading: "## Mengapa Perawatan Kaki-Kaki Sangat Penting?"

    Strategi deteksi fragment heading:
    1. Heading kedua diawali kata sambung (sangat, yang, itu, dst.)
    2. Heading kedua pendek (< 30 char) dan diakhiri tanda tanya/seru (fragment)
    3. Heading kedua TIDAK diakhiri titik (bukan kalimat lengkap)
    """
    heading_pattern = re.compile(r"^(#{1,3})\s+(.+)$")
    lines = text.split("\n")
    merged_lines: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        heading_match = heading_pattern.match(line.strip())

        # Jika baris kosong atau bukan heading, langsung simpan
        if not heading_match or not merged_lines:
            merged_lines.append(line)
            i += 1
            continue

        # Cari heading terakhir di merged_lines (skip blank lines ke belakang)
        prev_heading_idx = None
        for j in range(len(merged_lines) - 1, -1, -1):
            stripped = merged_lines[j].strip()
            if heading_pattern.match(stripped):
                prev_heading_idx = j
                break
            # Hanya skip blank lines — jika ada konten non-heading, berhenti
            if stripped:
                break

        # Jika tidak ada heading sebelumnya yang berdekatan, simpan apa adanya
        if prev_heading_idx is None:
            merged_lines.append(line)
            i += 1
            continue

        prev_stripped = merged_lines[prev_heading_idx].strip()
        prev_heading_match = heading_pattern.match(prev_stripped)

        current_heading_text = heading_match.group(2).strip()
        current_level = heading_match.group(1)
        prev_level = prev_heading_match.group(1)
        prev_heading_text = prev_heading_match.group(2).strip()

        # Hanya merge jika level heading sama (## dengan ##, bukan # dengan ##)
        if current_level != prev_level:
            merged_lines.append(line)
            i += 1
            continue

        # Kriteria fragment: heading pendek yang bukan kalimat lengkap dan bukan known section
        # - Length < 30 char (heading utuh biasanya > 30 char)
        # - Tidak diakhiri titik (bukan kalimat lengkap)
        # - Bukan known section name (Kesimpulan, Penutup, FAQ, dll)
        is_short_fragment = (
            len(current_heading_text) < 30
            and not current_heading_text.endswith(".")
            and current_heading_text.lower().strip() not in KNOWN_SECTIONS
        )

        if is_short_fragment:
            # Gabungkan: ganti heading pertama, hapus blank lines + heading kedua
            merged_heading = f"{prev_level} {prev_heading_text} {current_heading_text}"
            merged_lines[prev_heading_idx] = f"\n{merged_heading}\n"

            # Hapus blank lines antara heading sebelumnya dan heading saat ini
            while len(merged_lines) > prev_heading_idx + 1:
                merged_lines.pop()

            logger.debug(
                f"Smart Heading Merger: '{prev_heading_text}' + '{current_heading_text}' "
                f"→ '{prev_heading_text} {current_heading_text}'"
            )
        else:
            merged_lines.append(line)

        i += 1

    return "\n".join(merged_lines)


def chunk_text_section_aware(text: str, max_chars: int = 1500) -> list[str]:
    """
    Memotong teks artikel berdasarkan Section H2/H3 utuh.

    Prinsip Utama:
    1. Menjaga keutuhan konteks (tidak memotong kalimat di tengah section).
    2. Jika satu section melebihi `max_chars`, potong per paragraf namun WAJIB
       menempelkan Judul Section `[Section: ...] ` di awal setiap potongan.
    """
    if not text.strip():
        return []

    # Jika teks belum memiliki Markdown Heading, bersihkan dulu
    if not re.search(r"^#{1,3}\s+", text, re.MULTILINE):
        text = clean_pdf_text(text)

    # Split berdasarkan Heading
    parts = H2_H3_REGEX.split(text)
    chunks: list[str] = []
    current_heading = "Pendahuluan"

    i = 0
    while i < len(parts):
        part = parts[i].strip()
        if not part:
            i += 1
            continue

        # Jika bagian ini adalah Heading (misal: "## Prosedur Penerbitan")
        if H2_H3_REGEX.match(part):
            current_heading = part.replace("#", "").strip()
            i += 1
            continue

        # Bagian ini adalah isi teks (body) di bawah current_heading
        body_text = part

        # Skenario A: Ukuran section masih di bawah batas max_chars -> Ambil utuh!
        if len(body_text) <= max_chars:
            chunk = f"[{current_heading}]\n{body_text}"
            chunks.append(chunk)
        else:
            # Skenario B: Section terlalu panjang -> Potong per paragraf dengan prepending Judul Section
            paragraphs = body_text.split("\n\n")
            temp_chunk = f"[{current_heading}]\n"

            for para in paragraphs:
                p_clean = para.strip()
                if not p_clean:
                    continue

                if len(temp_chunk) + len(p_clean) <= max_chars:
                    temp_chunk += p_clean + "\n\n"
                else:
                    # Simpan chunk yang sudah penuh
                    if len(temp_chunk.strip()) > len(f"[{current_heading}]"):
                        chunks.append(temp_chunk.strip())

                    # Buat chunk baru dengan menempelkan kembali judul section
                    temp_chunk = f"[{current_heading}]\n{p_clean}\n\n"

            # Simpan sisa paragraf terakhir
            if len(temp_chunk.strip()) > len(f"[{current_heading}]"):
                chunks.append(temp_chunk.strip())

        i += 1

    # Filter chunk yang terlalu pendek/sampah (< 50 karakter)
    return [c for c in chunks if len(c.strip()) > 50]


def get_embedding(text: str) -> list[float]:
    """Mengubah string teks menjadi vektor 384-dimensi."""
    return model.encode([text]).tolist()[0]


def ingest_brand_article(
    brand: str,
    article_text: str,
    source: str = "external_reference",
    content_type: str | None = None,
) -> int:
    """
    Mengingest 1 artikel referensi ke database Supabase:
    1. Chunking teks secara Section-Aware
    2. Hitung embedding vektor tiap chunk
    3. Simpan ke tabel `reference_chunks` (termasuk label content_type jika tersedia)
    4. Perbarui Rata-rata Vektor Centroid Brand di tabel `brand_centroids`

    Args:
        brand:        Nama brand pemilik artikel.
        article_text: Teks artikel utuh yang sudah diekstrak dari PDF.
        source:       Label sumber asal artikel (default: 'external_reference').
        content_type: Klasifikasi intent artikel ('informasi', 'pertanyaan', 'transaksional').
                      Digunakan untuk filtering RAG retrieval berdasarkan jenis konten.
    """
    chunks = chunk_text_section_aware(article_text)
    if not chunks:
        logger.warning(
            f"Tidak ada chunk valid yang dihasilkan dari artikel brand '{brand}'")
        return 0

    embeddings = model.encode(chunks).tolist()

    rows_to_insert = [
        {
            "brand": brand,
            "content": chunk_text,
            "embedding": emb,
            "source": source,
            "content_type": content_type,
        }
        for chunk_text, emb in zip(chunks, embeddings)
    ]

    # Batch Insert ke tabel reference_chunks
    response = supabase.table("reference_chunks").insert(
        rows_to_insert).execute()
    inserted_count = len(
        response.data) if response.data else len(rows_to_insert)

    # Perbarui Vektor Centroid Brand secara dinamis
    update_brand_centroid(brand)

    logger.info(
        f"Berhasil meng-ingest {inserted_count} chunk untuk brand '{brand}' (type: {content_type})")
    return inserted_count


def update_brand_centroid(brand: str) -> None:
    """
    Menghitung dan memperbarui rata-rata Vektor Centroid untuk suatu brand.
    Centroid ini digunakan oleh Fast Brand Detector (Layer 2).
    """
    import json

    try:
        # Ambil semua embedding milik brand dari reference_chunks
        result = (
            supabase.table("reference_chunks")
            .select("embedding")
            .eq("brand", brand)
            .execute()
        )

        if not result.data:
            return

        parsed_embeddings: list[list[float]] = []

        for row in result.data:
            raw_emb = row.get("embedding")
            if not raw_emb:
                continue

            # Jika Supabase mengembalikan vector sebagai string "[0.1, 0.2, ...]"
            if isinstance(raw_emb, str):
                try:
                    parsed_emb = json.loads(raw_emb)
                except json.JSONDecodeError:
                    # Fallback jika format string pgvector PostgreSQL "[0.1,-0.2]"
                    clean_str = raw_emb.strip("[]")
                    parsed_emb = [float(x.strip())
                                  for x in clean_str.split(",") if x.strip()]
            else:
                parsed_emb = raw_emb

            if parsed_emb and isinstance(parsed_emb, list):
                parsed_embeddings.append([float(x) for x in parsed_emb])

        if not parsed_embeddings:
            logger.warning(f"Tidak ada embedding valid untuk brand '{brand}'")
            return

        total_count = len(parsed_embeddings)
        vector_dim = len(parsed_embeddings[0])

        # Hitung rata-rata tiap elemen vektor (Centroid Calculation)
        centroid = [
            sum(emb[i] for emb in parsed_embeddings) / total_count
            for i in range(vector_dim)
        ]

        # Simpan atau update ke tabel brand_centroids (Upsert)
        supabase.table("brand_centroids").upsert({
            "brand": brand,
            "centroid": centroid,
            "total_chunks": total_count,
        }).execute()

        logger.info(
            f"Centroid brand '{brand}' berhasil diperbarui dari {total_count} chunks.")

    except Exception as err:
        logger.error(
            f"Gagal meng-update centroid untuk brand '{brand}': {err}")
