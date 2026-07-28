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

# ─── Transform Profiles (Domain-Neutral) ──────────────────────────────────────
# Setiap profil mendefinisikan angle penulisan tanpa menyebut istilah domain
# spesifik agar berlaku universal untuk semua brand/industri.

TRANSFORM_PROFILES = [
    {
        "label": "praktis-tips",
        "angle": (
            "Tulis ulang artikel dari sudut PANDUAN PRAKTIS & TIPS ACTIONABLE.\n"
            "- Setiap section HARUS berisi minimal 2 langkah konkret yang bisa "
            "langsung diterapkan pembaca.\n"
            "- Gunakan bahasa perintah: 'Lakukan...', 'Pastikan...', 'Periksa...'.\n"
            "- Berikan contoh situasi nyata.\n"
            "- Judul H1 WAJIB mengandung kata kerja atau frasa aksi."
        ),
        "temperature": 0.75,
        "title_modifier_hint": "X Tips/Cara …",
    },
    {
        "label": "analisis-teknis",
        "angle": (
            "Tulis ulang artikel dari sudut ANALISIS MENDALAM & DATA TEKNIS.\n"
            "- Setiap section HARUS mengandung data spesifik: angka, spesifikasi, "
            "parameter.\n"
            "- Jelaskan MEKANISME dan PROSES secara detail.\n"
            "- Gunakan istilah teknis yang tepat dan jelaskan artinya.\n"
            "- Judul H1 WAJIB mencerminkan kedalaman analisis."
        ),
        "temperature": 0.60,
        "title_modifier_hint": "Komponen/Cara Kerja …",
    },
    {
        "label": "perbandingan-studi-kasus",
        "angle": (
            "Tulis ulang artikel dari sudut PERBANDINGAN & STUDI KASUS.\n"
            "- Setiap section HARUS mengandung perbandingan atau contoh kasus.\n"
            "- Gunakan format: 'Kondisi A vs Kondisi B', "
            "'Sebelum vs Sesudah'.\n"
            "- Sertakan minimal 1 studi kasus realistis.\n"
            "- Judul H1 WAJIB mengandung unsur perbandingan atau hasil."
        ),
        "temperature": 0.70,
        "title_modifier_hint": "Biaya …: A vs B",
    },
    {
        "label": "masalah-kesalahan",
        "angle": (
            "Tulis ulang artikel dari sudut MASALAH UMUM & KESALAHAN.\n"
            "- Setiap section HARUS membahas masalah, kesalahan, atau miskonsepsi.\n"
            "- Untuk setiap masalah: jelaskan PENYEBAB, DAMPAK, dan CARA MENGHINDARI.\n"
            "- Gunakan pola: 'Banyak orang mengira X, padahal Y'.\n"
            "- Judul H1 WAJIB mengandung unsur peringatan."
        ),
        "temperature": 0.65,
        "title_modifier_hint": "Penyebab/Tanda …",
    },
    {
        "label": "panduan-pemula",
        "angle": (
            "Tulis ulang artikel dari sudut PANDUAN LENGKAP UNTUK PEMULA.\n"
            "- Jelaskan dari DASAR: asumsikan pembaca belum tahu apa-apa.\n"
            "- Gunakan ANALOGI sederhana untuk menjelaskan konsep.\n"
            "- DILARANG menggunakan istilah teknis tanpa penjelasan.\n"
            "- Judul H1 WAJIB ramah pemula."
        ),
        "temperature": 0.80,
        "title_modifier_hint": "Panduan … untuk Pemula",
    },
]


def get_transform_profile(variation_index: int) -> dict:
    """
    Return profil transform untuk variation_index tertentu.

    Index 1 = base (tidak perlu transform, return sentinel).
    Index 2..6 → profiles[0..4].
    Index > 6 → cycle: (variation_index - 2) % 5.

    Returns:
        Dict dengan keys: label, angle, temperature, title_modifier_hint.
    """
    if variation_index <= 1:
        return {
            "label": "base",
            "angle": "",
            "temperature": 0.70,
            "title_modifier_hint": "",
        }

    profile_idx = (variation_index - 2) % len(TRANSFORM_PROFILES)
    return TRANSFORM_PROFILES[profile_idx]


# ─── Variation Config (untuk article_generator) ──────────────────────────────
# Mapping lengkap variation_index → angle, user_hint, temperature.
# Disatukan di sini agar tidak ada drift temperature antar modul.

_VARIATION_CONFIG = {
    1: {
        "label": "default",
        "angle": "",
        "user_hint": "",
        "temperature": 0.70,
    },
    2: {
        "label": "praktis-tips",
        "angle": (
            "═══ VARIASI ARTIKEL #2: PANDUAN PRAKTIS & TIPS ACTIONABLE ═══\n"
            "Artikel ini WAJIB berbeda dari variasi lain. Fokus UTAMA:\n"
            "- Setiap section HARUS berisi minimal 2 TIPS atau LANGKAH KONKRET yang bisa langsung diterapkan pembaca.\n"
            "- Gunakan bahasa perintah/actionable: 'Lakukan...', 'Pastikan...', 'Periksa...', 'Gunakan...'.\n"
            "- Berikan contoh situasi nyata: 'Jika Anda mengalami X, maka lakukan Y'.\n"
            "- DILARANG menulis penjelasan teoritis panjang. Prioritaskan langkah praktis.\n"
            "- Judul H1 WAJIB mengandung kata kerja atau frasa aksi (contoh: 'Cara...', 'Tips...', 'Panduan...').\n"
        ),
        "user_hint": "Ingat: artikel ini harus berisi tips dan langkah praktis. Setiap section minimal 2 tips konkret. Gunakan bahasa perintah.",
        "temperature": 0.75,
    },
    3: {
        "label": "analisis-teknis",
        "angle": (
            "═══ VARIASI ARTIKEL #3: ANALISIS MENDALAM & DATA TEKNIS ═══\n"
            "Artikel ini WAJIB berbeda dari variasi lain. Fokus UTAMA:\n"
            "- Setiap section HARUS mengandung DATA SPESIFIK: angka, spesifikasi teknis, ukuran, atau parameter.\n"
            "- Jelaskan MEKANISME dan PROSES secara detail: bagaimana komponen bekerja, apa yang terjadi secara teknis.\n"
            "- Gunakan istilah teknis yang tepat dan jelaskan artinya untuk pembaca awam.\n"
            "- DILARANG menulis klaim generik tanpa bukti angka atau penjelasan mekanisme.\n"
            "- Judul H1 WAJIB mencerminkan kedalaman (contoh: 'Analisis...', 'Panduan Teknis...', 'Spesifikasi...').\n"
        ),
        "user_hint": "Ingat: artikel ini harus penuh data teknis dan analisis mendalam. Setiap section butuh angka/spesifikasi konkret.",
        "temperature": 0.60,
    },
    4: {
        "label": "perbandingan-studi-kasus",
        "angle": (
            "═══ VARIASI ARTIKEL #4: PERBANDINGAN & STUDI KASUS ═══\n"
            "Artikel ini WAJIB berbeda dari variasi lain. Fokus UTAMA:\n"
            "- Setiap section HARUS mengandung salah satu: perbandingan sebelum/sesudah, pro/kontra, atau studi kasus nyata.\n"
            "- Gunakan format perbandingan: 'Kondisi A vs Kondisi B', 'Sebelum perawatan vs Setelah perawatan'.\n"
            "- Ceritakan minimal 1 STUDI KASUS fiktif tapi realistis: 'Bapak X mengalami Y, setelah melakukan Z hasilnya...'\n"
            "- DILARANG menulis hanya penjelasan satu arah tanpa membandingkan atau memberikan contoh kasus.\n"
            "- Judul H1 WAJIB mengandung unsur perbandingan atau hasil (contoh: 'Hasil...', 'Perbandingan...', 'Sebelum vs Sesudah...').\n"
        ),
        "user_hint": "Ingat: artikel ini harus berisi perbandingan dan studi kasus. Setiap section butuh kontras atau contoh nyata.",
        "temperature": 0.70,
    },
    5: {
        "label": "masalah-kesalahan",
        "angle": (
            "═══ VARIASI ARTIKEL #5: MASALAH UMUM & KESALAHAN YANG SERING TERJADI ═══\n"
            "Artikel ini WAJIB berbeda dari variasi lain. Fokus UTAMA:\n"
            "- Setiap section HARUS membahas MASALAH, KESALAHAN, atau MISKONSEPSI yang sering terjadi.\n"
            "- Untuk setiap masalah: jelaskan PENYEBAB, DAMPAK konkret, dan CARA MENGHINDARI.\n"
            "- Gunakan pola: 'Banyak orang mengira X, padahal Y' atau 'Kesalahan umum: melakukan A yang menyebabkan B'.\n"
            "- DILARANG menulis hanya tips positif tanpa menyebutkan masalah/kesalahan yang perlu dihindari.\n"
            "- Judul H1 WAJIB mengandung unsur peringatan (contoh: 'Kesalahan...', 'Hindari...', 'Jangan...', 'Masalah...').\n"
        ),
        "user_hint": "Ingat: artikel ini harus membahas masalah dan kesalahan umum. Setiap section butuh pola masalah-penyebab-solusi.",
        "temperature": 0.65,
    },
    6: {
        "label": "panduan-pemula",
        "angle": (
            "═══ VARIASI ARTIKEL #6: PANDUAN LENGKAP UNTUK PEMULA ═══\n"
            "Artikel ini WAJIB berbeda dari variasi lain. Fokus UTAMA:\n"
            "- Jelaskan dari DASAR: asumsikan pembaca belum tahu apa-apa tentang topik ini.\n"
            "- Gunakan ANALOGI sederhana: 'Ibarat X, komponen ini berfungsi seperti Y'.\n"
            "- Tambahkan section FAQ atau penjelasan istilah teknis yang mungkin asing bagi pemula.\n"
            "- DILARANG menggunakan istilah teknis tanpa penjelasan. DILARANG berasumsi pembaca sudah paham.\n"
            "- Judul H1 WAJIB ramah pemula (contoh: 'Panduan Lengkap...', 'Mengenal...', 'Apa Itu...', 'Dasar-dasar...').\n"
        ),
        "user_hint": "Ingat: artikel ini untuk pemula. Gunakan analogi, jelaskan dari dasar, hindari jargon tanpa penjelasan.",
        "temperature": 0.80,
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
