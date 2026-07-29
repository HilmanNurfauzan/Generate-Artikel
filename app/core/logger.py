"""
Centralized logging configuration for SEO Content Pipeline.

Menyediakan:
- File logging dengan rotasi harian (1 file per hari)
- Console logging untuk development
- Format yang konsisten di seluruh aplikasi

File log disimpan di: logs/YYYY-MM-DD.log
"""
import logging
import os
import sys
from datetime import datetime
from logging.handlers import TimedRotatingFileHandler

# ── Konstanta ──────────────────────────────────────────────────────────────────
LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "logs")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

_initialized = False


def setup_logging() -> None:
    """
    Inisialisasi logging untuk seluruh aplikasi.
    Dipanggil sekali saat startup (dari main.py atau streamlit).

    Mengkonfigurasi:
    - Root logger level
    - File handler dengan rotasi harian (midnight)
    - Console handler (stdout)
    """
    global _initialized
    if _initialized:
        return
    _initialized = True

    # Pastikan folder logs ada
    os.makedirs(LOG_DIR, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    # Hapus handler lama (mencegah duplikasi jika dipanggil ulang)
    root_logger.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # ── File Handler: rotasi harian, simpan 30 hari terakhir ──
    file_handler = TimedRotatingFileHandler(
        filename=os.path.join(LOG_DIR, "pipeline.log"),
        when="midnight",
        interval=1,
        backupCount=30,
        encoding="utf-8",
        utc=False,
    )
    # Rename file hasil rotasi menjadi: pipeline.log.YYYY-MM-DD
    file_handler.suffix = "%Y-%m-%d"
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # ── Console Handler: stdout ──
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Cegah library pihak ketiga membanjiri log
    for noisy in ("httpx", "httpcore", "urllib3", "openai", "google.genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root_logger.info(
        "Logging initialized — level=%s, dir=%s", LOG_LEVEL, os.path.abspath(
            LOG_DIR)
    )


def get_logger(name: str) -> logging.Logger:
    """
    Helper untuk mendapatkan named logger.

    Usage:
        from app.core.logger import get_logger
        logger = get_logger("my_module")

    Catatan: modul yang sudah pakai `logging.getLogger("name")` tetap berjalan
    normal karena konfigurasi diterapkan di root logger.
    """
    return logging.getLogger(name)
