import os
import sys

# Tambahkan root project ke sys.path agar import modul app berjalan di Streamlit
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")))

import time
import requests
import streamlit as st

from app.core.logger import setup_logging
from app.core.supabase_client import supabase


# Inisialisasi logging untuk dashboard
setup_logging()

APP_TITLE = "SEO Content Pipeline"
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📝",
    layout="wide",
)

STATUS_ICON = {
    "queued": "🕐", "processing": "⚡",
    "completed": "✅", "partial_failed": "⚠️", "failed": "❌",
}
ITEM_ICON = {
    "pending": "🕐", "processing": "⚡", "success": "✅", "failed": "❌",
}

st.title("SEO Content Pipeline Dashboard")
st.divider()

tab_upload, tab_monitor, tab_review, tab_regen, tab_ingest = st.tabs([
    "🚀 Upload & Generate",
    "⚙️ Batch Monitor",
    "📄 Review Artikel",
    "🔄 Regenerasi",
    "📚 Ingest Referensi",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & GENERATE
# ══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.subheader("Upload File Keyword")
    st.markdown(
        "Upload file **Excel (.xlsx/.xls)** atau **CSV (.csv)** yang berisi **1 kolom saja**: `Keyword SEO`.\n\n"
        "Pipeline akan otomatis:\n"
        "1. **Mendeteksi brand** dari keyword\n"
        "2. **Mengklasifikasikan intent** (informasi / pertanyaan / transaksional)\n"
        "3. **Mengambil kerangka heading** terbaik dari referensi brand\n"
        "4. **Menggenerate artikel SEO** secara paralel di background"
    )

    uploaded_file = st.file_uploader(
        "Pilih file keyword",
        type=["xlsx", "xls", "csv"],
        help="File Excel atau CSV dengan kolom 'Keyword SEO'",
    )

    if uploaded_file is not None:
        import pandas as pd
        try:
            if uploaded_file.name.endswith(".csv"):
                df_preview = pd.read_csv(uploaded_file)
            else:
                df_preview = pd.read_excel(uploaded_file)
            uploaded_file.seek(0)

            df_preview.columns = [str(c).strip() for c in df_preview.columns]
            st.success(f"✅ File terbaca: **{len(df_preview)} baris**")
            st.dataframe(df_preview.head(10), use_container_width=True)

            if "Keyword SEO" not in df_preview.columns:
                st.error("❌ Kolom **'Keyword SEO'** tidak ditemukan di file ini.")
            else:
                valid_count = df_preview["Keyword SEO"].dropna().astype(
                    str).str.strip()
                valid_count = len([k for k in valid_count if k])
                st.info(
                    f"🔍 **{valid_count} keyword valid** akan digenerate (brand & intent dideteksi otomatis)")

                # Input total artikel (looping per keyword)
                total_articles = st.number_input(
                    "Total artikel yang ingin dihasilkan",
                    min_value=valid_count,
                    max_value=valid_count * 10,
                    value=valid_count,
                    step=1,
                    help=(
                        f"Default = {valid_count} (1 artikel/keyword). "
                        f"Set lebih tinggi untuk generate beberapa variasi per keyword. "
                        f"Contoh: {valid_count * 4} = 4 artikel/keyword."
                    ),
                    key="total_articles_input",
                )
                if total_articles > valid_count:
                    per_kw = total_articles // valid_count
                    remainder = total_articles % valid_count
                    info_text = f"📊 {total_articles} artikel / {valid_count} keyword = ~{per_kw} artikel/keyword"
                    if remainder > 0:
                        info_text += f" ({remainder} keyword mendapat +1)"
                    st.info(info_text)

                if st.button("🚀 Mulai Generate Artikel", type="primary", use_container_width=True):
                    with st.spinner("Mengirim ke pipeline..."):
                        try:
                            params = {}
                            if total_articles > valid_count:
                                params["total_articles"] = total_articles

                            response = requests.post(
                                f"{API_BASE_URL}/api/upload",
                                files={
                                    "file": (uploaded_file.name, uploaded_file.getvalue())},
                                params=params,
                                timeout=30,
                            )
                            if response.status_code == 202:
                                data = response.json()
                                st.success(f"✅ {data['message']}")
                                st.info(
                                    f"**Batch ID:** `{data['batch_job_id']}`")
                                st.info(
                                    "Pantau progress di tab **⚙️ Batch Monitor**")
                                st.session_state["active_batch_id"] = str(
                                    data["batch_job_id"])
                            else:
                                st.error(
                                    f"❌ Error {response.status_code}: {response.text}")
                        except requests.exceptions.ConnectionError:
                            st.error(
                                "❌ Tidak bisa terhubung ke API. Pastikan `uvicorn` sudah berjalan di port 8000.")
                        except Exception as ex:
                            st.error(f"❌ {ex}")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab_monitor:
    st.subheader("Monitoring Batch Job")

    col_ref1, col_ref2, col_ref3 = st.columns([2, 2, 4])
    with col_ref1:
        if st.button("🔄 Refresh Manual", use_container_width=True):
            st.rerun()
    with col_ref2:
        auto_refresh = st.toggle("Auto-refresh (5 detik)", value=False)

    if auto_refresh:
        st.caption("⚡ Auto-refresh aktif — halaman diperbarui tiap 5 detik")
        time.sleep(5)
        st.rerun()

    active_id = st.session_state.get("active_batch_id")
    if active_id:
        st.info(f"📌 Batch aktif terakhir: `{active_id}`")

    batch_jobs = (
        supabase.table("batch_jobs")
        .select("*")
        .order("created_at", desc=True)
        .limit(30)
        .execute()
        .data
    )

    if not batch_jobs:
        st.info(
            "Belum ada batch job. Upload file keyword di tab **🚀 Upload & Generate**.")
    else:
        total_jobs = len(batch_jobs)
        running = sum(1 for j in batch_jobs if j["status"] == "processing")
        done = sum(1 for j in batch_jobs if j["status"] == "completed")
        failed = sum(1 for j in batch_jobs if j["status"] in (
            "failed", "partial_failed"))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Batch", total_jobs)
        m2.metric("⚡ Berjalan", running)
        m3.metric("✅ Selesai", done)
        m4.metric("❌ Gagal/Parsial", failed)

        st.divider()

        for job in batch_jobs:
            icon = STATUS_ICON.get(job["status"], "❓")
            total_items = job.get("total_items", 0)
            completed = job.get("completed_items", 0)
            failed_items = job.get("failed_items", 0)
            in_progress = total_items - completed - failed_items
            pct = round((completed + failed_items) / total_items *
                        100, 1) if total_items > 0 else 0
            articles_per_kw = job.get("articles_per_keyword", 1) or 1

            label = (
                f"{icon} **{job.get('source_filename', 'N/A')}** — "
                f"{job['status'].upper()} — {pct}% ({completed}/{total_items})"
            )
            if articles_per_kw > 1:
                label += f" — 📊 {articles_per_kw} artikel/keyword"

            container = st.container(border=True)
            with container:
                col_l, col_r = st.columns([6, 1])
                with col_l:
                    st.markdown(label)
                with col_r:
                    is_active = active_id and str(job["id"]) == active_id
                    if is_active:
                        st.badge("AKTIF", color="green")

                if total_items > 0:
                    progress_val = (completed + failed_items) / total_items
                    st.progress(progress_val)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total", total_items)
                c2.metric("✅ Berhasil", completed)
                c3.metric("❌ Gagal", failed_items)
                c4.metric("⏳ Proses", in_progress)

                info_cols = st.columns(3)
                info_cols[0].caption(f"ID: `{job['id']}`")
                info_cols[1].caption(
                    f"Dibuat: {job.get('created_at', '-')[:19].replace('T', ' ')}")
                if job.get("finished_at"):
                    info_cols[2].caption(
                        f"Selesai: {job['finished_at'][:19].replace('T', ' ')}")

                if job["status"] in ("failed", "partial_failed") and failed_items > 0:
                    if st.button(f"🔁 Retry {failed_items} keyword gagal", key=f"retry-{job['id']}"):
                        try:
                            r = requests.post(
                                f"{API_BASE_URL}/api/batches/{job['id']}/retry-failed",
                                timeout=10,
                            )
                            if r.status_code == 200:
                                st.success(r.json().get(
                                    "message", "Retry berhasil"))
                                st.rerun()
                            else:
                                st.error(f"Gagal retry: {r.text}")
                        except Exception as ex:
                            st.error(str(ex))

                with st.expander("📋 Lihat detail keyword"):
                    items = (
                        supabase.table("batch_job_items")
                        .select("keyword_seo, status, detected_brand, brand_confidence, error_message, attempts, variation_index, updated_at")
                        .eq("batch_job_id", job["id"])
                        .order("created_at")
                        .execute()
                        .data
                    )
                    for item in items:
                        item_icon = ITEM_ICON.get(item["status"], "❓")
                        variation = item.get("variation_index", 1) or 1
                        col_kw, col_var, col_brand, col_st, col_att = st.columns([
                                                                                 4, 1, 3, 2, 1])
                        col_kw.write(f"{item_icon} `{item['keyword_seo']}`")
                        if variation > 1:
                            col_var.write(f"v{variation}")
                        else:
                            col_var.caption("-")
                        if item.get("detected_brand"):
                            conf = item.get("brand_confidence") or 0
                            col_brand.write(
                                f"🏷️ {item['detected_brand']} `{conf:.0%}`")
                        else:
                            col_brand.caption("brand belum terdeteksi")
                        col_st.write(item["status"])
                        col_att.write(f"×{item['attempts']}")
                        if item.get("error_message"):
                            st.caption(f"   ⚠️ {item['error_message'][:120]}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — REVIEW ARTIKEL (Markdown + HTML Preview + Content Type)
# ══════════════════════════════════════════════════════════════════════════════
with tab_review:
    st.subheader("Review & Approval Artikel")

    col_filter, col_type_filter, col_count = st.columns([2, 2, 1])
    with col_filter:
        selected_status = st.selectbox(
            "Filter status",
            ["semua", "pending", "needs_review", "revised", "approved", "rejected", "published"],
            key="filter_status_review",
        )
    with col_type_filter:
        selected_content_type = st.selectbox(
            "Filter tipe konten",
            ["semua", "informasi", "pertanyaan", "transaksional"],
            key="filter_content_type_review",
        )

    articles = (
        supabase.table("draft_articles")
        .select("*")
        .order("created_at", desc=True)
        .execute()
        .data
    )

    # Terapkan filter status
    filtered = [a for a in articles if selected_status ==
                "semua" or a.get("status") == selected_status]

    # Terapkan filter content_type
    if selected_content_type != "semua":
        filtered = [a for a in filtered if a.get(
            "content_type") == selected_content_type]

    with col_count:
        st.metric("Artikel ditampilkan", f"{len(filtered)} / {len(articles)}")

    if not filtered:
        st.info("Tidak ada artikel dengan filter tersebut.")
    else:
        for article in filtered:
            status_badge = article["status"].upper()
            content_type_label = article.get("content_type", "-")
            brand_label = article.get("brand", "-")

            with st.expander(f"📄 **{article['keyword']}** — `{status_badge}` — 🏷️ {brand_label} — 📂 {content_type_label}"):
                st.caption(
                    f"Dibuat: {str(article.get('created_at', '-'))[:19].replace('T', ' ')}")

                # Tampilkan admin_notes jika ada
                admin_notes = article.get("admin_notes")
                if admin_notes:
                    st.warning(f"📝 **Catatan Admin:** {admin_notes}")

                # Toggle antara Markdown Editor dan HTML Preview
                view_mode = st.radio(
                    "Mode tampilan",
                    ["✏️ Markdown (Edit)", "🌐 HTML Preview", "📋 Copy HTML"],
                    horizontal=True,
                    key=f"view-mode-{article['id']}",
                )

                if view_mode == "✏️ Markdown (Edit)":
                    edited_content = st.text_area(
                        "Isi artikel (Markdown)",
                        article["draft_content"],
                        height=350,
                        key=f"content-{article['id']}",
                    )
                elif view_mode == "🌐 HTML Preview":
                    html_content = article.get("content_html", "")
                    if html_content:
                        st.markdown(html_content, unsafe_allow_html=True)
                    else:
                        st.warning(
                            "Versi HTML belum tersedia untuk artikel ini.")
                    edited_content = article["draft_content"]
                else:
                    # Mode Copy HTML: tampilkan raw HTML sebagai code block
                    html_content = article.get("content_html", "")
                    if html_content:
                        st.code(html_content, language="html")
                    else:
                        st.warning(
                            "Versi HTML belum tersedia untuk artikel ini.")
                    edited_content = article["draft_content"]

                # SEO Checklist
                checklist = article.get("seo_checklist") or {}
                if checklist:
                    st.write("**SEO Checklist:**")
                    check_cols = st.columns(2)
                    items_list = list(checklist.items())
                    mid = len(items_list) // 2
                    for i, (key, value) in enumerate(items_list):
                        col = check_cols[0] if i < mid else check_cols[1]
                        icon = "✅" if value is True or (isinstance(
                            value, (int, float)) and value) else "⚠️"
                        col.write(f"{icon} `{key}`: **{value}**")

                st.divider()

                # Action buttons
                col1, col2, col3, col4, col5 = st.columns(5)

                if col1.button("💾 Simpan Revisi", key=f"save-{article['id']}", use_container_width=True):
                    # Konversi ulang MD ke HTML saat revisi disimpan
                    from app.services.html_exporter import convert_markdown_to_html
                    updated_html = convert_markdown_to_html(edited_content)

                    supabase.table("draft_articles").update({
                        "draft_content": edited_content,
                        "content_html": updated_html,
                        "status": "revised",
                    }).eq("id", article["id"]).execute()
                    st.success(
                        "✅ Revisi disimpan (Markdown & HTML diperbarui)")
                    st.rerun()

                if col2.button("✅ Approve", key=f"approve-{article['id']}", use_container_width=True):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/api/articles/{article['id']}/approve",
                            timeout=30,
                        )
                        if resp.status_code == 200:
                            st.success(
                                "✅ Artikel disetujui & sedang di-ingest ke referensi")
                            st.rerun()
                        else:
                            st.error(f"Gagal approve: {resp.text[:200]}")
                    except requests.exceptions.ConnectionError:
                        st.error(
                            "❌ API tidak tersedia. Jalankan uvicorn terlebih dahulu.")

                # Reject dengan catatan admin (auto-regenerate di background)
                with col3.popover("❌ Reject", use_container_width=True):
                    reject_notes = st.text_area(
                        "Catatan revisi untuk penulis:",
                        key=f"reject-notes-{article['id']}",
                        placeholder="Contoh: Terlalu repetitif, tambah info teknis tentang kompresor...",
                        height=100,
                    )
                    if st.button(
                        "Kirim Reject & Regenerate",
                        key=f"reject-confirm-{article['id']}",
                        type="primary",
                        disabled=not reject_notes.strip(),
                    ):
                        try:
                            resp = requests.post(
                                f"{API_BASE_URL}/api/articles/{article['id']}/reject",
                                json={"admin_notes": reject_notes.strip()},
                                timeout=10,
                            )
                            if resp.status_code == 200:
                                st.success(
                                    "❌ Artikel ditolak. Regenerasi otomatis berjalan di background...")
                                st.rerun()
                            else:
                                st.error(f"Gagal reject: {resp.text[:200]}")
                        except requests.exceptions.ConnectionError:
                            st.error("❌ API tidak tersedia.")

                # Manual retry regenerate (hanya jika auto-regenerate gagal: status masih rejected + ada notes)
                if article["status"] == "rejected" and admin_notes:
                    if col4.button(
                        "🔄 Retry Regenerate",
                        key=f"regenerate-{article['id']}",
                        use_container_width=True,
                    ):
                        with st.spinner("Merevisi artikel berdasarkan catatan admin..."):
                            try:
                                resp = requests.post(
                                    f"{API_BASE_URL}/api/articles/{article['id']}/regenerate",
                                    timeout=120,
                                )
                                if resp.status_code == 200:
                                    st.success("🔄 Artikel berhasil direvisi!")
                                    st.rerun()
                                else:
                                    st.error(
                                        f"Gagal regenerate: {resp.text[:200]}")
                            except requests.exceptions.ConnectionError:
                                st.error("❌ API tidak tersedia.")
                else:
                    col4.empty()

                if col5.button("🗑️ Hapus", key=f"delete-{article['id']}", use_container_width=True):
                    supabase.table("draft_articles").delete().eq(
                        "id", article["id"]).execute()
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — REGENERASI (Monitoring artikel yang di-reject & auto-regenerate)
# ══════════════════════════════════════════════════════════════════════════════
with tab_regen:
    st.subheader("Monitoring Artikel Regenerasi")
    st.markdown(
        "Artikel yang di-**reject** dengan catatan admin akan otomatis di-**regenerate** di background.\n\n"
        "Status alur:\n"
        "- `rejected` → sedang menunggu / gagal regenerate\n"
        "- `revised` → berhasil di-regenerate, siap di-review ulang"
    )

    col_ref_regen, _ = st.columns([2, 6])
    with col_ref_regen:
        if st.button("🔄 Refresh", key="refresh_regen_btn", use_container_width=True):
            st.rerun()

    # Ambil artikel yang pernah di-reject (punya admin_notes)
    regen_articles = (
        supabase.table("draft_articles")
        .select("*")
        .in_("status", ["rejected", "revised"])
        .order("created_at", desc=True)
        .execute()
        .data
    )

    # Filter hanya yang punya admin_notes
    regen_articles = [a for a in regen_articles if a.get("admin_notes")]

    if not regen_articles:
        st.info(
            "Belum ada artikel yang di-regenerate.\n\n"
            "Untuk meregenerate artikel:\n"
            "1. Buka tab **📄 Review Artikel**\n"
            "2. Klik **❌ Reject** pada artikel yang ingin direvisi\n"
            "3. Tulis catatan revisi → klik **Kirim Reject & Regenerate**\n"
            "4. Artikel otomatis di-regenerate di background"
        )
    else:
        # Metrics
        revised_count = sum(
            1 for a in regen_articles if a["status"] == "revised")
        rejected_count = sum(
            1 for a in regen_articles if a["status"] == "rejected")

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Regenerasi", len(regen_articles))
        m2.metric("✅ Berhasil (revised)", revised_count)
        m3.metric("⏳ Menunggu/Gagal (rejected)", rejected_count)

        st.divider()

        for article in regen_articles:
            status_icon = "✅" if article["status"] == "revised" else "⏳"
            brand_label = article.get("brand", "-")
            keyword_label = article.get("keyword", "-")

            with st.expander(
                f"{status_icon} **{keyword_label}** — `{article['status'].upper()}` — 🏷️ {brand_label}"
            ):
                # Info metadata
                col_meta1, col_meta2 = st.columns(2)
                with col_meta1:
                    st.caption(f"ID: `{article['id']}`")
                    st.caption(
                        f"Dibuat: {str(article.get('created_at', '-'))[:19].replace('T', ' ')}")
                with col_meta2:
                    st.caption(f"Keyword: `{keyword_label}`")
                    st.caption(f"Brand: `{brand_label}`")

                # Catatan admin
                st.warning(
                    f"📝 **Catatan Admin:** {article.get('admin_notes', '-')}")

                # Status badge
                if article["status"] == "revised":
                    st.success(
                        "✅ Artikel berhasil di-regenerate. Silakan review di tab **📄 Review Artikel**.")
                else:
                    st.warning(
                        "⏳ Artikel masih berstatus `rejected`. "
                        "Kemungkinan auto-regenerate gagal. "
                        "Gunakan tombol **🔄 Retry Regenerate** di tab Review."
                    )

                # Toggle preview konten
                view_regen = st.radio(
                    "Mode tampilan",
                    ["🌐 HTML Preview", "✏️ Markdown"],
                    horizontal=True,
                    key=f"regen-view-{article['id']}",
                )

                if view_regen == "🌐 HTML Preview":
                    html_content = article.get("content_html", "")
                    if html_content:
                        st.markdown(html_content, unsafe_allow_html=True)
                    else:
                        st.info("HTML belum tersedia.")
                else:
                    st.text_area(
                        "Konten artikel",
                        article.get("draft_content", ""),
                        height=300,
                        key=f"regen-content-{article['id']}",
                        disabled=True,
                    )

                # Action: approve langsung dari tab regenerasi
                st.divider()
                col_act1, col_act2, col_act3 = st.columns(3)

                if col_act1.button(
                    "✅ Approve",
                    key=f"regen-approve-{article['id']}",
                    use_container_width=True,
                ):
                    try:
                        resp = requests.post(
                            f"{API_BASE_URL}/api/articles/{article['id']}/approve",
                            timeout=30,
                        )
                        if resp.status_code == 200:
                            st.success(
                                "✅ Artikel disetujui & di-ingest ke referensi!")
                            st.rerun()
                        else:
                            st.error(f"Gagal approve: {resp.text[:200]}")
                    except requests.exceptions.ConnectionError:
                        st.error("❌ API tidak tersedia.")

                if article["status"] == "rejected" and col_act2.button(
                    "🔄 Retry Regenerate",
                    key=f"regen-retry-{article['id']}",
                    use_container_width=True,
                ):
                    with st.spinner("Merevisi artikel..."):
                        try:
                            resp = requests.post(
                                f"{API_BASE_URL}/api/articles/{article['id']}/regenerate",
                                timeout=120,
                            )
                            if resp.status_code == 200:
                                st.success("🔄 Berhasil direvisi!")
                                st.rerun()
                            else:
                                st.error(f"Gagal: {resp.text[:200]}")
                        except requests.exceptions.ConnectionError:
                            st.error("❌ API tidak tersedia.")

                if col_act3.button(
                    "🗑️ Hapus",
                    key=f"regen-delete-{article['id']}",
                    use_container_width=True,
                ):
                    supabase.table("draft_articles").delete().eq(
                        "id", article["id"]).execute()
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — INGEST REFERENSI (Dengan info Centroid & Structure)
# ══════════════════════════════════════════════════════════════════════════════
with tab_ingest:
    st.subheader("Ingest Artikel Referensi per Brand")
    st.markdown(
        "Upload file **ZIP** berisi folder per brand, masing-masing berisi artikel **PDF**.\n\n"
        "Pipeline akan otomatis:\n"
        "1. **Chunk** teks secara Section-Aware\n"
        "2. **Embed** dan simpan ke `reference_chunks`\n"
        "3. **Ekstrak metadata struktur** (heading, CTA, FAQ) ke `reference_structures`\n"
        "4. **Hitung vektor centroid** brand ke `brand_centroids`"
    )

    st.info(
        "**Struktur ZIP yang diharapkan:**\n"
        "```\n"
        "brand_articles.zip\n"
        "├── Eseslo/\n"
        "│   ├── artikel-slo-1.pdf\n"
        "│   └── artikel-slo-2.pdf\n"
        "├── 26 Motor Bogor/\n"
        "│   └── jual-motor.pdf\n"
        "└── PLN Pusertif/\n"
        "    └── referensi.pdf\n"
        "```\n"
        "Nama **folder** = nama **brand** yang akan disimpan di database."
    )

    zip_file = st.file_uploader(
        "Pilih file ZIP",
        type=["zip"],
        key="zip_uploader",
        help="ZIP berisi folder per brand, tiap folder berisi file PDF",
    )

    col_src, col_sync = st.columns([3, 1])
    with col_src:
        source_tag = st.selectbox(
            "Tag sumber chunk",
            ["external_reference", "approved_article"],
            help="'external_reference' untuk artikel dari luar, 'approved_article' untuk artikel yang sudah diapprove",
            key="source_tag_select",
        )
    with col_sync:
        sync_mode = st.checkbox(
            "Tunggu selesai (sync)",
            value=False,
            help="Jika dicentang, proses sinkron — tunggu selesai. Default: background.",
            key="sync_mode_check",
        )

    if zip_file is not None:
        st.divider()

        import zipfile as _zipfile
        import io as _io

        try:
            raw_bytes = zip_file.read()
            with _zipfile.ZipFile(_io.BytesIO(raw_bytes)) as zf:
                all_names = zf.namelist()
                brands_preview = sorted({
                    name.split("/")[0].strip()
                    for name in all_names
                    if "/" in name
                    and not name.endswith("/")
                    and not name.startswith("__MACOSX")
                    and name.lower().endswith(".pdf")
                })
                pdfs_preview = [
                    n for n in all_names
                    if n.lower().endswith(".pdf") and not n.startswith("__MACOSX")
                ]

            st.write(
                f"**Preview:** {len(pdfs_preview)} PDF dari {len(brands_preview)} brand")
            for b in brands_preview:
                count = sum(1 for n in pdfs_preview if n.startswith(b + "/"))
                st.write(f"  🏷️ `{b}` — {count} artikel PDF")

        except Exception as e:
            st.error(f"File ZIP tidak valid: {e}")
            raw_bytes = b""
            brands_preview = []

        st.divider()

        if raw_bytes and st.button("🚀 Mulai Ingest", type="primary", key="start_ingest_btn", use_container_width=True):
            with st.spinner("Mengingest artikel referensi ke database..."):
                try:
                    ingest_resp = requests.post(
                        f"{API_BASE_URL}/api/ingest/zip",
                        files={"file": (zip_file.name, raw_bytes,
                                        "application/zip")},
                        params={"source": source_tag,
                                "sync": str(sync_mode).lower()},
                        timeout=300 if sync_mode else 30,
                    )
                    if ingest_resp.status_code in (200, 202):
                        data = ingest_resp.json()
                        if sync_mode:
                            st.success(
                                f"✅ Ingest selesai! "
                                f"{data.get('total_pdfs', 0)} PDF → {data.get('total_chunks', 0)} chunk tersimpan"
                            )
                            if data.get("skipped_files"):
                                st.warning(
                                    f"⚠️ File dilewati: {', '.join(data['skipped_files'][:5])}")
                            if data.get("errors"):
                                st.error("Error:\n" + "\n".join(data["errors"][:5]))
                        else:
                            st.success(
                                f"✅ {data.get('message', 'Ingest berjalan di background.')}\n\n"
                                f"Brand yang diproses: {', '.join(data.get('brands_found', []))}"
                            )
                    else:
                        st.error(
                            f"Gagal: {ingest_resp.status_code} — {ingest_resp.text[:300]}")
                except requests.exceptions.ReadTimeout:
                    st.error(
                        "⏱️ **Timeout (Lebih dari 5 Menit)!**\n\n"
                        "Proses ingestion memakan waktu terlalu lama. Silakan **hilangkan centang pada 'Tunggu selesai (sync)'** "
                        "agar proses berjalan secara background tanpa memicu timeout di Streamlit UI."
                    )
                except requests.exceptions.RequestException as req_err:
                    st.error(f"❌ Gagal menghubungi server API: {req_err}")

    st.divider()

    # Status Brand Centroids & Reference Structures
    st.subheader("Status Brand Database")

    if st.button("🔄 Refresh", key="refresh_chunks_btn"):
        st.rerun()

    # Tampilkan data dari brand_centroids (lebih akurat daripada hitung manual)
    try:
        centroids = supabase.table("brand_centroids").select(
            "brand, total_chunks, updated_at").execute().data
        structures = supabase.table("reference_structures").select(
            "brand, content_type").execute().data

        if centroids:
            st.write("**Brand Centroids (Embedding Vectors):**")
            cols = st.columns(3)
            for idx, centroid in enumerate(centroids):
                # Hitung berapa banyak reference_structures per brand
                struct_count = sum(
                    1 for s in structures if s["brand"] == centroid["brand"])
                cols[idx % 3].metric(
                    centroid["brand"],
                    f"{centroid['total_chunks']} chunks | {struct_count} struktur",
                )
        else:
            st.info("Belum ada brand centroids. Upload ZIP untuk memulai ingest.")

    except Exception as e:
        # Fallback jika tabel brand_centroids belum ada
        try:
            chunks_res = supabase.table(
                "reference_chunks").select("brand").execute()
            from collections import Counter
            brand_counts = Counter(row["brand"] for row in chunks_res.data)
            if brand_counts:
                cols = st.columns(3)
                for idx, (brand_key, count) in enumerate(sorted(brand_counts.items())):
                    cols[idx % 3].metric(brand_key, f"{count} chunk")
            else:
                st.info("Belum ada reference chunks. Upload ZIP untuk memulai.")
        except Exception as fallback_err:
            st.error(f"Tidak bisa ambil data: {fallback_err}")
