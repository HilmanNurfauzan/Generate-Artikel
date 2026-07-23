import re
from groq import Groq
from app.core.config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)

# Pola heading yang umum dipakai di artikel brand
_FAQ_PATTERNS = re.compile(
    r"(faq|pertanyaan.*(sering|umum)|tanya\s*jawab|q\s*&\s*a|apa\s+itu|"
    r"bagaimana\s+cara|berapa\s+lama|apakah\s+bisa)",
    re.IGNORECASE,
)
_H2_PATTERN = re.compile(r"^#{1,3}\s+(.+)", re.MULTILINE)


def _detect_structure_from_chunks(chunks: list[str]) -> dict:
    """
    Analisis reference chunks untuk mendeteksi:
    - Apakah artikel brand menggunakan FAQ section
    - Di mana posisi FAQ (awal / tengah / akhir artikel) berdasarkan urutan heading
    - Pola heading H2 yang sering muncul (untuk panduan struktur LLM)
    """
    combined = "\n".join(chunks)

    # Kumpulkan semua heading secara berurutan
    all_headings = _H2_PATTERN.findall(combined)

    has_faq = False
    faq_position = "akhir"  # default jika tidak ditemukan

    for idx, heading in enumerate(all_headings):
        if _FAQ_PATTERNS.search(heading):
            has_faq = True
            total = len(all_headings)
            if total <= 1:
                faq_position = "akhir"
            elif idx < total / 3:
                faq_position = "awal"
            elif idx < total * 2 / 3:
                faq_position = "tengah"
            else:
                faq_position = "akhir"
            break

    # Fallback: cek di body teks jika tidak ada di heading
    if not has_faq and _FAQ_PATTERNS.search(combined):
        has_faq = True
        # Hitung posisi karakter relatif
        faq_match = _FAQ_PATTERNS.search(combined)
        pos_ratio = faq_match.start() / max(len(combined), 1)
        if pos_ratio < 0.33:
            faq_position = "awal"
        elif pos_ratio < 0.66:
            faq_position = "tengah"
        else:
            faq_position = "akhir"

    # Kumpulkan sample heading (max 6 unik) sebagai panduan struktur
    seen: set[str] = set()
    sample_headings: list[str] = []
    for h in all_headings:
        h_clean = h.strip()
        if h_clean.lower() not in seen and len(h_clean) > 3:
            seen.add(h_clean.lower())
            sample_headings.append(h_clean)
        if len(sample_headings) >= 6:
            break

    return {
        "has_faq": has_faq,
        "faq_position": faq_position,   # "awal" | "tengah" | "akhir"
        "sample_headings": sample_headings,
    }



def generate_article(
    brief: dict,
    context_chunks: list[str],
    brand_name: str,
    brand_context: str,
) -> str:
    """
    Input:
        brief:          output dari keyword_brief.generate_brief()
        context_chunks: hasil rag_retriever (list potongan teks referensi brand)
        brand_name:     brand yang terdeteksi otomatis
        brand_context:  domain context brand (dari reference_chunks)
    Output: artikel dalam format Markdown
    """
    context_text = "\n\n---\n\n".join(context_chunks)

    # Deteksi struktur dari referensi brand
    structure = _detect_structure_from_chunks(context_chunks)

    # Instruksi FAQ — hanya diminta jika referensi brand memiliki pola FAQ,
    # dan posisinya mengikuti letak FAQ di referensi (awal / tengah / akhir)
    faq_instruction = (
        f"- Sertakan section FAQ di bagian **{structure['faq_position']}** artikel "
        f"(sesuai pola referensi brand), jawab secara substantif berdasarkan domain {brand_name}"
        if structure["has_faq"]
        else "- JANGAN tambahkan section FAQ — referensi brand tidak menggunakan pola FAQ"
    )


    # Panduan struktur dari heading yang terdeteksi
    heading_guide = ""
    if structure["sample_headings"]:
        heading_list = "\n".join(f"  * {h}" for h in structure["sample_headings"])
        heading_guide = (
            f"\nContoh pola heading dari referensi brand (gunakan sebagai panduan struktur):\n"
            f"{heading_list}\n"
        )

    system_prompt = f"""Kamu adalah penulis konten SEO profesional untuk brand {brand_name}.

IDENTITAS BRAND (WAJIB DIPATUHI):
- "{brand_name}" adalah nama PERUSAHAAN atau ORGANISASI, BUKAN nama produk, proses, atau layanan generik.
- Jangan pernah mendefinisikan "{brand_name}" sebagai "proses sertifikasi" atau istilah teknis lainnya.
- Posisikan "{brand_name}" sebagai penyedia layanan/jasa yang membantu klien.

Konteks domain brand (dari referensi resmi):
{brand_context}
{heading_guide}
Ikuti secara ketat:
- Primary keyword WAJIB muncul di H1 dan 100 kata pertama
- Minimal 3 heading H2, mengikuti struktur dari referensi brand
- Tone & gaya bahasa mengikuti referensi brand di bawah ini
- Panjang artikel 800-1200 kata
{faq_instruction}
DILARANG:
- Menambahkan bagian yang tidak ada pola-nya di referensi brand
- Mendefinisikan nama brand sebagai sebuah proses atau istilah teknis

Format output: Markdown murni. Langsung tulis artikelnya, tanpa pengantar atau komentar.

Referensi gaya bahasa brand:
{context_text}
"""

    user_prompt = f"""Tulis artikel SEO dengan brief berikut:

Primary keyword: {brief['primary_keyword']}
LSI keywords: {', '.join(brief['lsi_keywords'])}
Search intent: {brief['search_intent']}
Target audience: {brief['target_audience']}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.4,
        max_tokens=2500,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    return response.choices[0].message.content.strip()