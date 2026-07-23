import sys
import os

# Tambahkan root project ke sys.path agar import `app.*` bisa dipakai
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import pandas as pd
from app.services.embedder import ingest_brand_article
from app.core.config import BRAND_NAME

# Folder default tempat file data disimpan
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))



def read_article_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def read_article_from_xlsx(file_path: str) -> str:
    """
    Baca konten referensi dari file Excel.
    Kolom 'Keyword SEO' digunakan sebagai konten utama.
    """
    df = pd.read_excel(file_path)
    df.columns = [str(c).strip() for c in df.columns]

    print(f"[INFO] Kolom ditemukan: {list(df.columns)}")
    print(f"[INFO] Total baris: {len(df)}")

    # Coba kolom 'Keyword SEO' (format baru)
    if "Keyword SEO" in df.columns:
        keywords = df["Keyword SEO"].dropna().astype(str).str.strip()
        rows = [k for k in keywords if k]
        print(f"[INFO] Menggunakan kolom 'Keyword SEO': {len(rows)} keyword ditemukan")
        return "\n".join(rows)

    # Fallback: gabung semua kolom jika struktur tidak dikenali
    print("[INFO] Kolom 'Keyword SEO' tidak ditemukan, menggabungkan semua kolom...")
    rows = df.apply(lambda r: " ".join(r.dropna().astype(str)), axis=1).tolist()
    return "\n".join(rows)



def resolve_path(file_input: str) -> str:
    """Resolve path: coba langsung, lalu coba di folder data/."""
    file_input = file_input.strip().strip('"').strip("'")

    if os.path.exists(file_input):
        return file_input

    # Coba cari di folder data/
    in_data = os.path.join(DATA_DIR, file_input)
    if os.path.exists(in_data):
        return in_data

    return file_input  # kembalikan asli supaya error message jelas


def main():
    print(f"[INFO] Brand: {BRAND_NAME}")
    print(f"[INFO] Folder data default: {DATA_DIR}")
    print(f"[INFO] File tersedia di folder data:")
    if os.path.exists(DATA_DIR):
        for f in os.listdir(DATA_DIR):
            print(f"        - {f}")
    else:
        print("        (folder data/ belum ada)")

    print()
    file_input = input(f"Masukkan nama file atau path lengkap (.txt / .xlsx / .csv) [default: keywords.xlsx]: ").strip()

    if not file_input:
        file_input = "keywords.xlsx"

    file_path = resolve_path(file_input)

    if not os.path.exists(file_path):
        print(f"[ERROR] File tidak ditemukan: {file_path}")
        sys.exit(1)

    ext = os.path.splitext(file_path)[1].lower()
    print(f"[INFO] Membaca file: {file_path}")

    if ext == ".txt":
        article_text = read_article_from_txt(file_path)
    elif ext in (".xlsx", ".xls"):
        article_text = read_article_from_xlsx(file_path)
    elif ext == ".csv":
        df = pd.read_csv(file_path)
        df.columns = [str(c).strip() for c in df.columns]
        if "Keyword SEO" in df.columns:
            keywords = df["Keyword SEO"].dropna().astype(str).str.strip().tolist()
            article_text = "\n".join([k for k in keywords if k])
        else:
            article_text = df.apply(lambda r: " ".join(r.dropna().astype(str)), axis=1).str.cat(sep="\n")
    else:
        print(f"[ERROR] Format tidak didukung: {ext}")
        sys.exit(1)

    if not article_text.strip():
        print("[ERROR] Konten kosong.")
        sys.exit(1)

    word_count = len(article_text.split())
    print(f"[INFO] Total konten: {word_count} kata — memulai ingest untuk brand '{BRAND_NAME}'...")
    count = ingest_brand_article(brand=BRAND_NAME, article_text=article_text)
    print(f"[OK] {count} chunk berhasil disimpan ke Supabase untuk brand '{BRAND_NAME}'")


if __name__ == "__main__":
    main()