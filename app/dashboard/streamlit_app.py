import sys
import os
import time

# Tambahkan root project ke sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import requests
import streamlit as st
from app.core.supabase_client import supabase

APP_TITLE = "SEO Content Pipeline"

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="📝",
    layout="wide",
)


STATUS_ICON = {
    "queued": "🕐", "processing": "⚡",
    "completed": "✅", "partial_failed": "⚠️", "failed": "❌",
}
STATUS_COLOR = {
    "queued": "blue", "processing": "orange",
    "completed": "green", "partial_failed": "orange", "failed": "red",
}
ITEM_ICON = {
    "pending": "🕐", "processing": "⚡", "success": "✅", "failed": "❌",
}

# ─── Konfigurasi ──────────────────────────────────────────────────────────────
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("SEO Content Pipeline Dashboard")
st.divider()


# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_upload, tab_monitor, tab_review, tab_ingest = st.tabs([
    "🚀 Upload & Generate",
    "⚙️ Batch Monitor",
    "📄 Review Artikel",
    "📚 Ingest Referensi",
])



# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — UPLOAD & GENERATE
# ══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    st.subheader("Upload File Keyword")
    st.markdown(
        "Upload file **Excel (.xlsx/.xls)** atau **CSV (.csv)** yang berisi kolom `Keyword SEO`. "
        "Pipeline akan otomatis menggenerate artikel untuk setiap keyword secara paralel di background."
    )   

    uploaded_file = st.file_uploader(
        "Pilih file keyword",
        type=["xlsx", "xls", "csv"],
        help="File Excel atau CSV dengan kolom 'Keyword SEO'",
    )

    if uploaded_file is not None:
        # Preview file sebelum submit
        import pandas as pd
        try:
            if uploaded_file.name.endswith(".csv"):
                df_preview = pd.read_csv(uploaded_file)
            else:
                df_preview = pd.read_excel(uploaded_file)
            uploaded_file.seek(0)  # reset pointer setelah preview

            df_preview.columns = [str(c).strip() for c in df_preview.columns]
            st.success(f"✅ File terbaca: **{len(df_preview)} baris**")
            st.dataframe(df_preview.head(10), use_container_width=True)

            if "Keyword SEO" not in df_preview.columns:
                st.error("❌ Kolom **'Keyword SEO'** tidak ditemukan di file ini.")
            else:
                valid_count = df_preview["Keyword SEO"].dropna().astype(str).str.strip()
                valid_count = len([k for k in valid_count if k])
                st.info(f"🔍 **{valid_count} keyword valid** akan digenerate")

                if st.button("🚀 Mulai Generate Artikel", type="primary", use_container_width=True):
                    with st.spinner("Mengirim ke pipeline..."):
                        try:
                            response = requests.post(
                                f"{API_BASE_URL}/api/upload",
                                files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                                timeout=30,
                            )
                            if response.status_code == 202:
                                data = response.json()
                                st.success(f"✅ {data['message']}")
                                st.info(f"**Batch ID:** `{data['batch_job_id']}`")
                                st.info("Pantau progress di tab **⚙️ Batch Monitor**")
                                # Simpan batch_job_id aktif ke session state
                                st.session_state["active_batch_id"] = str(data["batch_job_id"])
                            else:
                                st.error(f"❌ Error {response.status_code}: {response.text}")
                        except requests.exceptions.ConnectionError:
                            st.error("❌ Tidak bisa terhubung ke API. Pastikan `uvicorn` sudah berjalan di port 8000.")
                        except Exception as ex:
                            st.error(f"❌ {ex}")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — BATCH MONITOR
# ══════════════════════════════════════════════════════════════════════════════
with tab_monitor:
    st.subheader("Monitoring Batch Job")

    # Kontrol refresh
    col_ref1, col_ref2, col_ref3 = st.columns([2, 2, 4])
    with col_ref1:
        if st.button("🔄 Refresh Manual", use_container_width=True):
            st.rerun()
    with col_ref2:
        auto_refresh = st.toggle("Auto-refresh (5 detik)", value=False)

    # Auto-refresh logic
    if auto_refresh:
        st.caption("⚡ Auto-refresh aktif — halaman diperbarui tiap 5 detik")
        time.sleep(5)
        st.rerun()

    # Highlight batch aktif jika ada
    active_id = st.session_state.get("active_batch_id")
    if active_id:
        st.info(f"📌 Batch aktif terakhir: `{active_id}`")

    # Ambil semua batch jobs
    batch_jobs = (
        supabase.table("batch_jobs")
        .select("*")
        .order("created_at", desc=True)
        .limit(30)
        .execute()
        .data
    )

    if not batch_jobs:
        st.info("Belum ada batch job. Upload file keyword di tab **🚀 Upload & Generate**.")
    else:
        # Summary metrics di atas
        total_jobs = len(batch_jobs)
        running = sum(1 for j in batch_jobs if j["status"] == "processing")
        done = sum(1 for j in batch_jobs if j["status"] == "completed")
        failed = sum(1 for j in batch_jobs if j["status"] in ("failed", "partial_failed"))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Batch", total_jobs)
        m2.metric("⚡ Berjalan", running)
        m3.metric("✅ Selesai", done)
        m4.metric("❌ Gagal/Parsial", failed)

        st.divider()

        # Detail tiap batch job
        for job in batch_jobs:
            icon = STATUS_ICON.get(job["status"], "❓")
            total_items = job.get("total_items", 0)
            completed = job.get("completed_items", 0)
            failed_items = job.get("failed_items", 0)
            in_progress = total_items - completed - failed_items
            pct = round((completed + failed_items) / total_items * 100, 1) if total_items > 0 else 0

            label = (
                f"{icon} **{job.get('source_filename', 'N/A')}** — "
                f"{job['status'].upper()} — {pct}% ({completed}/{total_items})"
            )

            # Highlight batch aktif
            container = st.container(border=True)
            with container:
                col_l, col_r = st.columns([6, 1])
                with col_l:
                    st.markdown(label)
                with col_r:
                    is_active = active_id and str(job["id"]) == active_id
                    if is_active:
                        st.badge("AKTIF", color="green")

                # Progress bar
                if total_items > 0:
                    progress_val = (completed + failed_items) / total_items
                    st.progress(progress_val)

                # Metrics row
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total", total_items)
                c2.metric("✅ Berhasil", completed)
                c3.metric("❌ Gagal", failed_items)
                c4.metric("⏳ Proses", in_progress)

                # Meta info
                info_cols = st.columns(3)
                info_cols[0].caption(f"ID: `{job['id']}`")
                info_cols[1].caption(f"Dibuat: {job.get('created_at', '-')[:19].replace('T', ' ')}")
                if job.get("finished_at"):
                    info_cols[2].caption(f"Selesai: {job['finished_at'][:19].replace('T', ' ')}")

                # Retry button untuk yang gagal
                if job["status"] in ("failed", "partial_failed") and failed_items > 0:
                    if st.button(f"🔁 Retry {failed_items} keyword gagal", key=f"retry-{job['id']}"):
                        try:
                            r = requests.post(
                                f"{API_BASE_URL}/api/batches/{job['id']}/retry-failed",
                                timeout=10,
                            )
                            if r.status_code == 200:
                                st.success(r.json().get("message", "Retry berhasil"))
                                st.rerun()
                            else:
                                st.error(f"Gagal retry: {r.text}")
                        except Exception as ex:
                            st.error(str(ex))

                # Detail keyword per item
                with st.expander("📋 Lihat detail keyword"):
                    items = (
                        supabase.table("batch_job_items")
                        .select("keyword_seo, status, detected_brand, brand_confidence, error_message, attempts, updated_at")
                        .eq("batch_job_id", job["id"])
                        .order("created_at")
                        .execute()
                        .data
                    )
                    for item in items:
                        item_icon = ITEM_ICON.get(item["status"], "❓")
                        col_kw, col_brand, col_st, col_att = st.columns([4, 3, 2, 1])
                        col_kw.write(f"{item_icon} `{item['keyword_seo']}`")
                        # Tampilkan brand yang terdeteksi
                        if item.get("detected_brand"):
                            conf = item.get("brand_confidence") or 0
                            col_brand.write(f"🏷️ {item['detected_brand']} `{conf:.0%}`")
                        else:
                            col_brand.caption("brand belum terdeteksi")
                        col_st.write(item["status"])
                        col_att.write(f"×{item['attempts']}")
                        if item.get("error_message"):
                            st.caption(f"   ⚠️ {item['error_message'][:120]}")



# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — REVIEW ARTIKEL
# ══════════════════════════════════════════════════════════════════════════════
with tab_review:
    st.subheader("Review & Approval Artikel")

    col_filter, col_count = st.columns([3, 1])
    with col_filter:
        selected_status = st.selectbox(
            "Filter status",
            ["semua", "pending", "revised", "approved", "rejected", "published"],
            key="filter_status_review",
        )

    articles = (
        supabase.table("draft_articles")
        .select("*")
        .order("created_at", desc=True)
        .execute()
        .data
    )
    filtered = [a for a in articles if selected_status == "semua" or a["status"] == selected_status]

    with col_count:
        st.metric("Artikel ditampilkan", f"{len(filtered)} / {len(articles)}")

    if not filtered:
        st.info("Tidak ada artikel dengan status tersebut.")
    else:
        for article in filtered:
            status_badge = article["status"].upper()
            with st.expander(f"📄 **{article['keyword']}** — `{status_badge}`"):
                # Info artikel
                st.caption(f"Dibuat: {str(article.get('created_at', '-'))[:19].replace('T', ' ')}")

                edited_content = st.text_area(
                    "Isi artikel (Markdown)",
                    article["draft_content"],
                    height=350,
                    key=f"content-{article['id']}",
                )

                # SEO Checklist
                checklist = article.get("seo_checklist") or {}
                if checklist:
                    st.write("**SEO Checklist:**")
                    check_cols = st.columns(2)
                    items_list = list(checklist.items())
                    mid = len(items_list) // 2
                    for i, (key, value) in enumerate(items_list):
                        col = check_cols[0] if i < mid else check_cols[1]
                        icon = "✅" if value is True or (isinstance(value, (int, float)) and value) else "⚠️"
                        col.write(f"{icon} `{key}`: **{value}**")

                st.divider()

                # Action buttons
                col1, col2, col3, col4 = st.columns(4)
                if col1.button("💾 Simpan Revisi", key=f"save-{article['id']}", use_container_width=True):
                    supabase.table("draft_articles").update({
                        "draft_content": edited_content, "status": "revised"
                    }).eq("id", article["id"]).execute()
                    st.success("✅ Revisi disimpan")
                    st.rerun()

                if col2.button("✅ Approve", key=f"approve-{article['id']}", use_container_width=True):
                    supabase.table("draft_articles").update({
                        "status": "approved"
                    }).eq("id", article["id"]).execute()
                    st.success("✅ Artikel disetujui")
                    st.rerun()

                if col3.button("❌ Reject", key=f"reject-{article['id']}", use_container_width=True):
                    supabase.table("draft_articles").update({
                        "status": "rejected"
                    }).eq("id", article["id"]).execute()
                    st.warning("Artikel ditolak")
                    st.rerun()

                if col4.button("🗑️ Hapus", key=f"delete-{article['id']}", use_container_width=True):
                    supabase.table("draft_articles").delete().eq("id", article["id"]).execute()
                    st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — INGEST REFERENSI
# ══════════════════════════════════════════════════════════════════════════════
with tab_ingest:
    st.subheader("Ingest Artikel Referensi per Brand")
    st.markdown(
        "Upload file **ZIP** berisi folder per brand, masing-masing berisi artikel **PDF**. "
        "Pipeline akan otomatis chunk, embed, dan simpan ke `reference_chunks`."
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

        # Preview ZIP sebelum upload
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

            st.write(f"**Preview:** {len(pdfs_preview)} PDF dari {len(brands_preview)} brand")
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
                ingest_resp = requests.post(
                    f"{API_BASE_URL}/api/ingest/zip",
                    files={"file": (zip_file.name, raw_bytes, "application/zip")},
                    params={"source": source_tag, "sync": str(sync_mode).lower()},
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
                        st.warning(f"⚠️ File dilewati: {', '.join(data['skipped_files'][:5])}")
                    if data.get("errors"):
                        st.error("Error:\n" + "\n".join(data["errors"][:5]))
                else:
                    st.success(
                        f"✅ {data.get('message', 'Ingest berjalan di background.')}\n\n"
                        f"Brand yang diproses: {', '.join(data.get('brands_found', []))}"
                    )
            else:
                st.error(f"Gagal: {ingest_resp.status_code} — {ingest_resp.text[:300]}")

    st.divider()
    st.subheader("Status Reference Chunks per Brand")

    if st.button("🔄 Refresh", key="refresh_chunks_btn"):
        st.rerun()

    try:
        chunks_res = supabase.table("reference_chunks").select("brand").execute()
        from collections import Counter
        brand_counts = Counter(row["brand"] for row in chunks_res.data)
        if brand_counts:
            cols = st.columns(3)
            for idx, (brand_key, count) in enumerate(sorted(brand_counts.items())):
                cols[idx % 3].metric(brand_key, f"{count} chunk")
        else:
            st.info("Belum ada reference chunks. Upload ZIP untuk memulai.")
    except Exception as e:
        st.error(f"Tidak bisa ambil data chunks: {e}")