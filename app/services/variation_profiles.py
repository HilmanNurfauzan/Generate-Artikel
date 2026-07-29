"""
Variation Profiles — Satu Sumber Profil Angle & Temperature

Modul ini adalah sumber tunggal (single source of truth) untuk profil
variasi artikel. Menghilangkan drift temperature antara article_generator
dan variation_engine (temuan D1).

Setiap profil berisi:
- label:              Nama angle (praktis-tips, analisis-teknis, dll.)
- angle:              Instruksi angle untuk LLM prompt.
- temperature:        Suhu LLM untuk variasi ini.
- title_modifier_hint: Pola judul H1 per angle (domain-neutral).
"""

import logging

logger = logging.getLogger("variation_profiles")

# ─── Content Perspectives (Domain-Neutral) ────────────────────────────────────
# Perspektif konten RINGAN — hanya mengarahkan sudut pandang penulisan ISI,
# TANPA mengatur format heading, H1, atau struktur. Heading tetap dikunci
# ke pola brand dari reference_structures.

CONTENT_PERSPECTIVES = [
    {
        "label": "praktis",
        "angle": (
            "Tekankan sisi PRAKTIS dari topik ini — utamakan informasi "
            "yang bisa langsung diterapkan pembaca, berikan contoh konkret "
            "dan langkah yang actionable."
        ),
        "temperature": 0.75,
    },
    {
        "label": "mendalam",
        "angle": (
            "Tekankan PEMAHAMAN MENDALAM — jelaskan mekanisme, proses, "
            "dan alasan teknis di balik setiap poin secara detail."
        ),
        "temperature": 0.65,
    },
    {
        "label": "dampak-risiko",
        "angle": (
            "Tekankan DAMPAK DAN RISIKO — fokus pada konsekuensi nyata "
            "jika diabaikan, urgensi bertindak, dan cara pencegahan."
        ),
        "temperature": 0.70,
    },
    {
        "label": "proses-prosedur",
        "angle": (
            "Tekankan PROSES DAN PROSEDUR — sajikan alur langkah demi "
            "langkah yang runtut, jelas, dan mudah diikuti pembaca."
        ),
        "temperature": 0.70,
    },
    {
        "label": "pemahaman-dasar",
        "angle": (
            "Tekankan PEMAHAMAN DASAR — jelaskan dari nol menggunakan "
            "bahasa sederhana dan analogi, cocok untuk pembaca yang baru "
            "pertama kali mengenal topik ini."
        ),
        "temperature": 0.75,
    },
]


def get_transform_profile(variation_index: int) -> dict:
    """
    Return profil transform untuk variation_index tertentu.

    Index 1 = base (tidak perlu transform, return sentinel).
    Index 2..6 → profiles[0..4].
    Index > 6 → cycle: (variation_index - 2) % 5.

    Returns:
        Dict dengan keys: label, angle, temperature.
    """
    if variation_index <= 1:
        return {
            "label": "base",
            "angle": "",
            "temperature": 0.70,
        }

    profile_idx = (variation_index - 2) % len(CONTENT_PERSPECTIVES)
    return CONTENT_PERSPECTIVES[profile_idx]


# ─── Variation Config (untuk article_generator) ──────────────────────────────
# Mapping lengkap variation_index → angle, user_hint, temperature.
# Disatukan di sini agar tidak ada drift temperature antar modul.
# Angle RINGAN: hanya mengarahkan perspektif konten, TANPA instruksi heading/H1.

_VARIATION_CONFIG = {
    1: {
        "label": "default",
        "angle": "",
        "user_hint": "",
        "temperature": 0.70,
    },
    2: {
        "label": "praktis",
        "angle": (
            "═══ PERSPEKTIF ARTIKEL INI ═══\n"
            "Tekankan sisi PRAKTIS dari topik ini — utamakan informasi "
            "yang bisa langsung diterapkan pembaca, berikan contoh konkret "
            "dan langkah yang actionable.\n"
        ),
        "user_hint": "Utamakan informasi praktis dan contoh yang bisa langsung diterapkan pembaca.",
        "temperature": 0.75,
    },
    3: {
        "label": "mendalam",
        "angle": (
            "═══ PERSPEKTIF ARTIKEL INI ═══\n"
            "Tekankan PEMAHAMAN MENDALAM — jelaskan mekanisme, proses, "
            "dan alasan teknis di balik setiap poin secara detail.\n"
        ),
        "user_hint": "Jelaskan mekanisme dan alasan teknis di balik setiap poin.",
        "temperature": 0.65,
    },
    4: {
        "label": "dampak-risiko",
        "angle": (
            "═══ PERSPEKTIF ARTIKEL INI ═══\n"
            "Tekankan DAMPAK DAN RISIKO — fokus pada konsekuensi nyata "
            "jika diabaikan, urgensi bertindak, dan cara pencegahan.\n"
        ),
        "user_hint": "Fokus pada dampak nyata dan risiko jika diabaikan.",
        "temperature": 0.70,
    },
    5: {
        "label": "proses-prosedur",
        "angle": (
            "═══ PERSPEKTIF ARTIKEL INI ═══\n"
            "Tekankan PROSES DAN PROSEDUR — sajikan alur langkah demi "
            "langkah yang runtut, jelas, dan mudah diikuti pembaca.\n"
        ),
        "user_hint": "Sajikan proses dan prosedur langkah demi langkah.",
        "temperature": 0.70,
    },
    6: {
        "label": "pemahaman-dasar",
        "angle": (
            "═══ PERSPEKTIF ARTIKEL INI ═══\n"
            "Tekankan PEMAHAMAN DASAR — jelaskan dari nol menggunakan "
            "bahasa sederhana dan analogi, cocok untuk pembaca yang baru "
            "pertama kali mengenal topik ini.\n"
        ),
        "user_hint": "Jelaskan dari dasar dengan bahasa sederhana dan analogi.",
        "temperature": 0.75,
    },
}


def get_variation_config(variation_index: int) -> dict:
    """
    Return konfigurasi variasi lengkap: angle, user_hint, temperature.

    Args:
        variation_index: 0 atau 1 = default, 2-6 = variasi spesifik,
                         >6 = cycle kembali ke 2.

    Returns:
        Dict dengan keys: label, angle, user_hint, temperature.
    """
    if variation_index <= 1:
        return _VARIATION_CONFIG[1]

    # Cycle: jika index > 6, cycle kembali (2, 3, 4, 5, 6, 2, 3, 4, ...)
    normalized = ((variation_index - 2) % 5) + 2
    return _VARIATION_CONFIG.get(normalized, _VARIATION_CONFIG[1])

