import re
from sentence_transformers import SentenceTransformer
from app.core.supabase_client import supabase

model = SentenceTransformer("all-MiniLM-L6-v2")

# ─── Konstanta ────────────────────────────────────────────────────────────────
MIN_CHUNK_CHARS = 80    # chunk terlalu pendek akan digabung ke chunk berikutnya
MAX_CHUNK_WORDS = 350   # batas atas kata per chunk sebelum dipotong lagi


def chunk_text(text: str) -> list[str]:
    """
    Semantic chunking berlapis:
      1. Potong per section heading (# H1 / ## H2 / ### H3)
         → setiap section menjadi satu chunk utuh
      2. Jika section terlalu panjang (> MAX_CHUNK_WORDS kata),
         potong lebih lanjut per paragraf (baris kosong)
      3. Jika paragraf masih terlalu panjang,
         potong per kalimat (titik / tanda tanya / seru)
      4. Buang chunk yang terlalu pendek (< MIN_CHUNK_CHARS karakter)
    """
    # Normalisasi baris kosong berlebih
    text = re.sub(r"\n{3,}", "\n\n", text.strip())

    # Langkah 1: Potong per heading Markdown (## atau ### di awal baris)
    sections = re.split(r"(?=\n#{1,3} )", text)

    chunks: list[str] = []
    for section in sections:
        section = section.strip()
        if not section:
            continue

        word_count = len(section.split())

        if word_count <= MAX_CHUNK_WORDS:
            # Section cukup pendek → langsung jadikan satu chunk
            chunks.append(section)
        else:
            # Langkah 2: Potong per paragraf
            paragraphs = [p.strip() for p in section.split("\n\n") if p.strip()]
            buffer = ""
            for para in paragraphs:
                candidate = (buffer + "\n\n" + para).strip() if buffer else para
                if len(candidate.split()) <= MAX_CHUNK_WORDS:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer)
                    # Langkah 3: Paragraf itu sendiri masih terlalu panjang
                    # → potong per kalimat
                    if len(para.split()) > MAX_CHUNK_WORDS:
                        chunks.extend(_split_by_sentence(para))
                    else:
                        buffer = para
            if buffer:
                chunks.append(buffer)

    # Langkah 4: Buang chunk terlalu pendek
    filtered = [c for c in chunks if len(c) >= MIN_CHUNK_CHARS]

    return filtered if filtered else [text]  # fallback: kembalikan teks utuh


def _split_by_sentence(text: str) -> list[str]:
    """Potong teks per kalimat, kumpulkan sampai mendekati MAX_CHUNK_WORDS."""
    # Pisahkan di akhir kalimat: titik/tanda tanya/seru + spasi + huruf kapital
    sentences = re.split(r"(?<=[.?!])\s+(?=[A-Z\u00C0-\u024F\u1E00-\u1EFF])", text)
    chunks: list[str] = []
    buffer = ""
    for sentence in sentences:
        candidate = (buffer + " " + sentence).strip() if buffer else sentence
        if len(candidate.split()) <= MAX_CHUNK_WORDS:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = sentence
    if buffer:
        chunks.append(buffer)
    return chunks


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    """Generate embedding vector untuk setiap chunk."""
    return model.encode(chunks).tolist()


def ingest_brand_article(
    brand: str,
    article_text: str,
    source: str = "external_reference",
) -> int:
    """
    Chunk artikel referensi brand, embed, dan simpan ke Supabase.

    Args:
        brand:        nama brand (misal "PLN Pusertif")
        article_text: isi artikel dalam plain text atau Markdown
        source:       tag asal chunk — "external_reference" atau "approved_article"

    Returns:
        jumlah chunk yang berhasil disimpan
    """
    chunks = chunk_text(article_text)
    embeddings = embed_chunks(chunks)

    rows = [
        {
            "brand": brand,
            "content": chunk,
            "embedding": emb,
            "source": source,
        }
        for chunk, emb in zip(chunks, embeddings)
    ]

    supabase.table("reference_chunks").insert(rows).execute()
    return len(rows)
