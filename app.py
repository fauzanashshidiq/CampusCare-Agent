import os
import pandas as pd
import streamlit as st
from agent import (
    CampusCareAgent,
    MODEL_NAME,
    buat_rekomendasi_mutu,
    inisialisasi_riwayat_awal,
)

st.set_page_config(
    page_title="CampusCare Agent - Pemantauan Mutu Kampus",
    layout="wide",
)

# Styling ringan agar tampilan lebih rapi dan bersih
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 12px 16px;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATH_TIKET = os.path.join(BASE_DIR, "data", "riwayat_tiket.csv")
PATH_SCRAPING = os.path.join(BASE_DIR, "scraping", "dataset_primer_ulasan_kampus.csv")


@st.cache_resource(show_spinner="Memuat model pre-trained IndoBERT...")
def load_agent():
    return CampusCareAgent(MODEL_NAME)


def load_tiket() -> pd.DataFrame:
    return inisialisasi_riwayat_awal(PATH_TIKET, PATH_SCRAPING)


def simpan_tiket(df: pd.DataFrame):
    df.to_csv(PATH_TIKET, index=False, encoding="utf-8-sig")


# Header Aplikasi
st.title("CampusCare Agent")
st.caption(
    "Sistem Pemantauan Mutu dan Triase Keluhan Layanan Kampus Berbasis IndoBERT"
)

# Sidebar Informasi Proyek
with st.sidebar:
    st.subheader("Informasi Sistem")
    st.markdown(
        f"""
        **CampusCare Agent** melakukan klasifikasi sentimen laporan mahasiswa dan meneruskannya ke divisi kampus terkait secara otomatis.

        - **Task NLP:** Aspect-Based Sentiment Analysis & Ticket Routing
        - **Model:** `{MODEL_NAME}`
        - **Data Primer:** Ulasan Aplikasi Akademik (Google Play Store)
        """
    )
    st.divider()
    st.markdown(
        "**Pengembang**  \n"
        "Muhammad Fauzan Ashshidiq  \n"
        "NIM: 1237050051"
    )

agent = load_agent()
df_tiket = load_tiket()

# Navigasi Tab Utama (tanpa emote)
tab1, tab2, tab3, tab4 = st.tabs([
    "Portal Mahasiswa",
    "Portal Divisi",
    "Dashboard Mutu",
    "Analisis Massal (CSV)",
])

# ==========================================================
# TAB 1: PORTAL MAHASISWA
# ==========================================================
with tab1:
    st.subheader("Kirim Laporan Layanan Kampus")
    st.write(
        "Masukkan keluhan, pertanyaan, atau masukan terkait layanan kampus. "
        "Sistem akan memprediksi sentimen dan meneruskan tiket ke divisi terkait."
    )

    contoh_cepat = st.selectbox(
        "Pilih contoh pesan (opsional):",
        [
            "-- Ketik manual di bawah --",
            "Server portal SIAKAD error dan down terus saat pengisian KRS, mohon segera diperbaiki!",
            "AC di ruang kelas gedung C lantai 3 mati total dan ruangannya panas sekali, mohon diperbaiki.",
            "Pelayanan di bagian akademik sangat ramah dan pengurusan surat aktif kuliah cepat selesai, terima kasih.",
            "Bagaimana prosedur pengajuan cicilan pembayaran UKT untuk semester ini?",
            "Status pembayaran UKT saya di sistem belum berubah lunas padahal sudah transfer di bank kemarin.",
        ],
    )

    default_teks = "" if contoh_cepat.startswith("--") else contoh_cepat

    with st.form("form_laporan"):
        pelapor = st.text_input("Nama / NIM (Opsional)", placeholder="Contoh: Fauzan - 1237050051")
        teks_laporan = st.text_area(
            "Isi Laporan / Ulasan",
            value=default_teks,
            height=120,
            placeholder="Tuliskan keluhan, pertanyaan, atau apresiasi layanan kampus di sini...",
        )
        submit = st.form_submit_button("Kirim Laporan", type="primary")

    if submit:
        if not teks_laporan.strip():
            st.warning("Silakan isi teks laporan terlebih dahulu.")
        else:
            with st.spinner("Memproses laporan dengan IndoBERT..."):
                nomor_baru = len(df_tiket) + 1
                hasil = agent.proses_laporan(teks_laporan, pelapor=pelapor, nomor_urut=nomor_baru)
                wp_info = agent.get_wordpiece_details(teks_laporan)

                df_baru = pd.concat([pd.DataFrame([hasil]), df_tiket], ignore_index=True)
                simpan_tiket(df_baru)
                df_tiket = df_baru

            st.success(f"Laporan berhasil diproses. Nomor Tiket: **{hasil['ticket_id']}**")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Sentimen", hasil["sentimen"], f"{hasil['confidence']}%")
            col2.metric("Aspek Layanan", hasil["aspek"])
            col3.metric("Divisi Tujuan", hasil["divisi_tujuan"])
            col4.metric("Prioritas", hasil["prioritas"])

            st.info(f"**Tindakan Agent:** {hasil['tindakan_agent']}")
            st.markdown(f"**Respon Otomatis:**  \n{hasil['respon_otomatis']}")

            with st.expander("Lihat Proses Tokenisasi WordPiece (IndoBERT)"):
                st.write(f"**Jumlah Token:** {len(wp_info['tokens'])}")
                st.write("**Token WordPiece:**")
                st.code(str(wp_info["tokens"]), language="python")
                if wp_info["subwords"]:
                    st.write("**Subword (`##`) Terdeteksi:**", ", ".join(wp_info["subwords"]))
                else:
                    st.write("**Subword (`##`) Terdeteksi:** Tidak ada (semua kata utuh dalam vocabulary).")
                st.write("**Token IDs:**")
                st.code(str(wp_info["token_ids"]), language="python")

    st.divider()
    st.subheader("Lacak Status Tiket")
    st.write("Pilih nomor tiket untuk melihat status penanganan dan catatan tindak lanjut dari divisi terkait.")

    tiket_ids = df_tiket["ticket_id"].tolist()
    if tiket_ids:
        cari_tiket = st.selectbox("Nomor Tiket:", tiket_ids, key="lacak_tiket")
        row_tiket = df_tiket[df_tiket["ticket_id"] == cari_tiket].iloc[0]

        t1, t2, t3 = st.columns(3)
        t1.metric("Status", row_tiket["status"])
        t2.metric("Divisi Penanggung Jawab", row_tiket["divisi_tujuan"])
        t3.metric("Prioritas", row_tiket["prioritas"])

        st.markdown(f"**Isi Laporan:** {row_tiket['teks_laporan']}")
        st.success(f"**Catatan Tindak Lanjut ({row_tiket['divisi_tujuan']}):**  \n{row_tiket['tindak_lanjut_divisi']}")

# ==========================================================
# TAB 2: PORTAL DIVISI
# ==========================================================
with tab2:
    st.subheader("Portal Tindak Lanjut Divisi")
    st.write(
        "Pilih divisi untuk melihat tiket yang masuk, memperbarui status penanganan, "
        "dan menambahkan catatan solusi untuk mahasiswa."
    )

    daftar_divisi = sorted(df_tiket["divisi_tujuan"].dropna().unique().tolist())
    divisi_aktif = st.selectbox("Pilih Divisi:", daftar_divisi)

    df_divisi = df_tiket[df_tiket["divisi_tujuan"] == divisi_aktif]

    d1, d2, d3 = st.columns(3)
    d1.metric("Total Tiket Divisi", len(df_divisi))
    d2.metric("Belum Selesai", int((df_divisi["status"] != "Selesai").sum()))
    d3.metric("Selesai", int((df_divisi["status"] == "Selesai").sum()))

    st.dataframe(
        df_divisi[[
            "ticket_id", "waktu", "pelapor", "teks_laporan",
            "sentimen", "prioritas", "status", "tindak_lanjut_divisi"
        ]],
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.markdown(f"#### Update Tindak Lanjut - {divisi_aktif}")

    tiket_divisi_ids = df_divisi["ticket_id"].tolist()
    if tiket_divisi_ids:
        pilih_tiket_div = st.selectbox("Pilih Nomor Tiket:", tiket_divisi_ids)
        detail_tiket = df_tiket[df_tiket["ticket_id"] == pilih_tiket_div].iloc[0]

        st.info(
            f"**Pelapor:** {detail_tiket['pelapor']} | **Sentimen:** {detail_tiket['sentimen']} | **Prioritas:** {detail_tiket['prioritas']}  \n"
            f"**Laporan:** {detail_tiket['teks_laporan']}"
        )

        with st.form("form_tindak_lanjut_divisi"):
            status_options = ["Open", "Diproses", "Menunggu Respon", "Selesai"]
            idx_status = status_options.index(detail_tiket["status"]) if detail_tiket["status"] in status_options else 0
            status_baru = st.selectbox("Status Penanganan:", status_options, index=idx_status)
            catatan_solusi = st.text_area(
                "Catatan Tindak Lanjut / Solusi:",
                value=str(detail_tiket["tindak_lanjut_divisi"]),
                height=100,
                placeholder="Contoh: Tim teknisi sudah memperbaiki server SIAKAD, silakan dicoba kembali.",
            )
            simpan_tl = st.form_submit_button("Simpan Perubahan", type="primary")

        if simpan_tl:
            df_tiket.loc[df_tiket["ticket_id"] == pilih_tiket_div, "status"] = status_baru
            df_tiket.loc[df_tiket["ticket_id"] == pilih_tiket_div, "tindak_lanjut_divisi"] = catatan_solusi.strip()
            simpan_tiket(df_tiket)
            st.success(f"Tiket **{pilih_tiket_div}** diperbarui menjadi **{status_baru}**.")
            st.rerun()

# ==========================================================
# TAB 3: DASHBOARD MUTU
# ==========================================================
with tab3:
    st.subheader("Dashboard Monitoring Mutu Layanan Kampus")

    tipe_alert, pesan_rekomendasi = buat_rekomendasi_mutu(df_tiket)
    if tipe_alert == "warning":
        st.warning(pesan_rekomendasi)
    elif tipe_alert == "success":
        st.success(pesan_rekomendasi)
    else:
        st.info(pesan_rekomendasi)

    total_laporan = len(df_tiket)
    jml_negatif = int((df_tiket["sentimen"] == "Negatif").sum())
    jml_positif = int((df_tiket["sentimen"] == "Positif").sum())
    jml_selesai = int((df_tiket["status"] == "Selesai").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Laporan", total_laporan)
    m2.metric("Keluhan (Negatif)", jml_negatif)
    m3.metric("Apresiasi (Positif)", jml_positif)
    m4.metric("Tiket Selesai", jml_selesai)

    st.divider()

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Distribusi Sentimen**")
        st.bar_chart(df_tiket["sentimen"].value_counts())

    with g2:
        st.markdown("**Jumlah Laporan per Divisi**")
        st.bar_chart(df_tiket["divisi_tujuan"].value_counts())

    st.divider()
    st.markdown("**Rekap Seluruh Tiket**")

    f1, f2 = st.columns(2)
    with f1:
        filter_sentimen = st.multiselect(
            "Filter Sentimen",
            options=["Negatif", "Netral", "Positif"],
            default=["Negatif", "Netral", "Positif"],
        )
    with f2:
        semua_divisi = sorted(df_tiket["divisi_tujuan"].dropna().unique().tolist())
        filter_divisi = st.multiselect(
            "Filter Divisi",
            options=semua_divisi,
            default=semua_divisi,
        )

    df_tampil = df_tiket[
        df_tiket["sentimen"].isin(filter_sentimen)
        & df_tiket["divisi_tujuan"].isin(filter_divisi)
    ]

    st.dataframe(
        df_tampil[[
            "ticket_id", "waktu", "pelapor", "teks_laporan",
            "sentimen", "aspek", "divisi_tujuan", "prioritas", "status", "tindak_lanjut_divisi"
        ]],
        use_container_width=True,
        hide_index=True,
    )

# ==========================================================
# TAB 4: ANALISIS MASSAL (CSV)
# ==========================================================
with tab4:
    st.subheader("Analisis Massal Ulasan (Batch CSV)")
    st.write(
        "Unggah file CSV yang memiliki kolom `teks_ulasan` atau gunakan sampel dataset hasil scraping "
        "untuk diproses secara massal oleh Agent."
    )

    uploaded_file = st.file_uploader("Upload file CSV", type=["csv"])
    pakai_sampel = st.checkbox("Gunakan sampel dari dataset hasil scraping Play Store")

    df_batch = None
    if uploaded_file is not None:
        df_batch = pd.read_csv(uploaded_file)
    elif pakai_sampel and os.path.exists(PATH_SCRAPING):
        df_batch = pd.read_csv(PATH_SCRAPING)

    if df_batch is not None:
        if "teks_ulasan" not in df_batch.columns:
            st.error("File CSV harus memiliki kolom bernama `teks_ulasan`.")
        else:
            st.write(f"Jumlah baris tersedia: **{len(df_batch)}** ulasan.")
            jumlah_proses = st.slider(
                "Jumlah ulasan yang diproses:",
                min_value=5,
                max_value=min(50, len(df_batch)),
                value=min(10, len(df_batch)),
            )

            if st.button("Jalankan Analisis Massal", type="primary"):
                hasil_batch = []
                progress = st.progress(0)
                subset = df_batch.head(jumlah_proses)

                for i, (_, row) in enumerate(subset.iterrows()):
                    nama_user = str(row["username"]) if "username" in subset.columns else f"Mahasiswa-{i+1}"
                    res = agent.proses_laporan(str(row["teks_ulasan"]), pelapor=nama_user, nomor_urut=i + 1)
                    hasil_batch.append(res)
                    progress.progress((i + 1) / jumlah_proses)

                df_hasil_batch = pd.DataFrame(hasil_batch)
                st.success(f"Selesai memproses {len(df_hasil_batch)} ulasan.")

                st.dataframe(
                    df_hasil_batch[[
                        "pelapor", "teks_laporan", "sentimen", "confidence",
                        "aspek", "divisi_tujuan", "prioritas", "tindakan_agent"
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )

                csv_out = df_hasil_batch.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    label="Download Hasil Analisis (CSV)",
                    data=csv_out,
                    file_name="hasil_triase_campuscare_agent.csv",
                    mime="text/csv",
                )
