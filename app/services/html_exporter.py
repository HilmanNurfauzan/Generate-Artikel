import logging
import markdown

logger = logging.getLogger("html_exporter")

# Extensions Markdown yang diaktifkan agar output HTML lebih kaya dan akurat
MARKDOWN_EXTENSIONS = [
    "tables",       # Mendukung tabel Markdown (| header | header |)
    "fenced_code",  # Mendukung blok kode (```)
    "nl2br",        # Mengubah newline tunggal menjadi <br> (perilaku natural)
    "sane_lists",   # Parsing list yang lebih konsisten dan predictable
]


def convert_markdown_to_html(markdown_text: str) -> str:
    """
    Mengonversi Markdown artikel hasil generate AI menjadi Semantic Clean HTML.

    Output HTML ini ditujukan untuk langsung di-inject ke Rich Text Editor
    CMS Client (Quill, TinyMCE, CKEditor, atau custom editor) tanpa
    perlu post-processing tambahan.

    Prinsip output:
    - Hanya menggunakan tag semantik murni (<h1>, <h2>, <p>, <ul>, <li>, <strong>)
    - Tidak ada inline style (tidak ada style="color: ...", style="background: ...")
    - Tidak ada tag <span> pembungkus yang tidak perlu

    Args:
        markdown_text: Teks artikel dalam format Markdown murni.

    Returns:
        String HTML bersih yang siap digunakan oleh CMS Client.
    """
    if not markdown_text or not markdown_text.strip():
        logger.warning("Menerima teks Markdown kosong untuk dikonversi ke HTML")
        return ""

    html_output = markdown.markdown(
        markdown_text,
        extensions=MARKDOWN_EXTENSIONS,
    )

    return html_output.strip()
