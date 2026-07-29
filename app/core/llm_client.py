import logging
import os
from app.core.config import (
    GROQ_API_KEY,
    NVIDIA_API_KEY,
    MISTRAL_API_KEY,
    GROQ_MODEL,
    NVIDIA_MODEL,
    MISTRAL_MODEL,
)

logger = logging.getLogger("llm_client")

# 1. Inisialisasi Klien Mistral AI API (Tier 1 Utama)
_mistral_client = None
if MISTRAL_API_KEY:
    try:
        from openai import OpenAI
        _mistral_client = OpenAI(
            base_url="https://api.mistral.ai/v1",
            api_key=MISTRAL_API_KEY,
        )
        logger.info("Inisialisasi Mistral API client berhasil")
    except Exception as e:
        logger.warning(f"Gagal inisialisasi Mistral API client: {e}")

# 2. Inisialisasi Klien NVIDIA AI API (Tier 2 Fallback)
_nvidia_client = None
if NVIDIA_API_KEY:
    try:
        from openai import OpenAI
        _nvidia_client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=NVIDIA_API_KEY,
        )
        logger.info("Inisialisasi NVIDIA API client berhasil")
    except Exception as e:
        logger.warning(f"Gagal inisialisasi NVIDIA API client: {e}")

# 3. Inisialisasi Klien Groq (Tier 3 Fallback)
_groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        _groq_client = Groq(api_key=GROQ_API_KEY)
        logger.info("Inisialisasi Groq API client berhasil")
    except Exception as e:
        logger.warning(f"Gagal inisialisasi Groq client: {e}")


def generate_llm_completion(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.5,
    max_tokens: int = 4096,
    mistral_model: str = MISTRAL_MODEL,
    nvidia_model: str = NVIDIA_MODEL,
    groq_model: str = GROQ_MODEL,
) -> str:
    """
    Fungsi pemanggil LLM hybrid dengan fallback multi-tier:
    1. Coba Mistral API terlebih dahulu (model: mistral/mistral-large-latest atau dari config).
    2. Jika Mistral gagal (quota/error), fallback ke NVIDIA API (model: z-ai/glm-5.2).
    3. Jika NVIDIA gagal, fallback ke Groq API (model: llama-3.3-70b-versatile).
    4. Jika semua gagal, lemparkan exception.
    """
    # 1. Coba Mistral API terlebih dahulu jika tersambung
    if _mistral_client:
        try:
            # Strip 'mistral/' prefix jika ada agar kompatibel dengan endpoint Mistral AI API
            model_to_use = mistral_model.replace("mistral/", "") if mistral_model.startswith("mistral/") else mistral_model
            response = _mistral_client.chat.completions.create(
                model=model_to_use,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if response and response.choices and response.choices[0].message.content:
                logger.info(f"LLM Success via Mistral API ({model_to_use})")
                return response.choices[0].message.content.strip()
        except Exception as err:
            logger.warning(f"Mistral API Error ({mistral_model}): {err}. Fallback ke NVIDIA API...")

    # 2. Fallback ke NVIDIA API
    if _nvidia_client:
        try:
            response = _nvidia_client.chat.completions.create(
                model=nvidia_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=1,
            )
            if response and response.choices and response.choices[0].message.content:
                logger.info(f"LLM Success via NVIDIA API ({nvidia_model})")
                return response.choices[0].message.content.strip()
        except Exception as err:
            logger.warning(f"NVIDIA API Error ({nvidia_model}): {err}. Fallback ke Groq API...")

    # 3. Fallback ke Groq API
    if _groq_client:
        try:
            response = _groq_client.chat.completions.create(
                model=groq_model,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            if response and response.choices and response.choices[0].message.content:
                logger.info(f"LLM Success via Groq ({groq_model})")
                return response.choices[0].message.content.strip()
        except Exception as err:
            logger.error(f"Groq API Error ({groq_model}): {err}")
            raise err

    raise RuntimeError("Tidak ada klien LLM (Mistral / NVIDIA / Groq) yang aktif atau berhasil merespons.")
