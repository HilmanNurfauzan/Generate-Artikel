import pandas as pd

REQUIRED_COLUMN = "Keyword SEO"


def parse_excel(file_path: str) -> list[dict]:
    """
    Baca file CSV/Excel dan kembalikan list keyword.
    Return: [{"keyword_seo": "..."}, ...]
    Raise ValueError kalau kolom wajib tidak ada atau file kosong.
    """
    if file_path.endswith(".csv"):
        df = pd.read_csv(file_path)
    else:
        df = pd.read_excel(file_path)

    # normalisasi nama kolom: strip whitespace, biar tidak gagal gara-gara
    # " Keyword SEO " vs "Keyword SEO"
    df.columns = [str(c).strip() for c in df.columns]

    if REQUIRED_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom '{REQUIRED_COLUMN}' tidak ditemukan. "
            f"Kolom yang ada: {list(df.columns)}"
        )

    # buang baris kosong / NaN di kolom keyword
    keywords = df[REQUIRED_COLUMN].dropna().astype(str).str.strip()
    keywords = [k for k in keywords if k]  # buang string kosong ""

    if not keywords:
        raise ValueError("Tidak ada keyword valid di file")

    # dedup sambil pertahankan urutan asli — file riset keyword kadang
    # ada duplikat antar baris (mis. variasi No urut beda tapi keyword sama)
    seen = set()
    result = []
    for kw in keywords:
        key = kw.lower()
        if key not in seen:
            seen.add(key)
            result.append({"keyword_seo": kw})

    return result