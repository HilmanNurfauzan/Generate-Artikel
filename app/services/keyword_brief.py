import json
import re
from groq import Groq
from app.core.config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)


def generate_brief(keyword_seo: str, brand_name: str, brand_context: str) -> dict:
    """
    Input:
        keyword_seo:   keyword final dari Excel
        brand_name:    brand yang terdeteksi otomatis oleh detect_brand()
        brand_context: gabungan konten reference_chunks brand tersebut
    Output: dict brief siap dipakai article_generator
    """
    system_prompt = f"""Kamu adalah SEO content strategist untuk brand {brand_name}.

Konteks domain brand:
{brand_context}

PENTING: Kamu akan menerima sebuah keyword SEO yang SUDAH FINAL — hasil riset
keyword yang sudah divalidasi tim SEO. Tugasmu BUKAN membuat ulang atau
mengganti keyword ini, tapi memperkayanya menjadi brief terstruktur.

Selalu balas HANYA dalam format JSON, tanpa markdown code block, tanpa teks
pembuka/penutup, dengan struktur persis:
{{
  "primary_keyword": "<harus SAMA PERSIS dengan keyword input>",
  "lsi_keywords": ["...", "...", "..."],
  "search_intent": "informational" | "transactional" | "navigational",
  "target_audience": "..."
}}"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        max_tokens=500,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Keyword SEO: {keyword_seo}"},
        ],
    )

    raw = response.choices[0].message.content.strip()
    # strip markdown code block kalau LLM tetap membungkusnya
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()

    brief = json.loads(raw)

    # Safety net: paksa primary_keyword tetap sama dengan input
    brief["primary_keyword"] = keyword_seo

    return brief