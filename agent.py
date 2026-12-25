import os
from datetime import datetime
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "mdhugol/indonesia-bert-sentiment-classification"

LABEL_MAP = {
    "LABEL_0": "Positif",
    "LABEL_1": "Netral",
    "LABEL_2": "Negatif",
    "positive": "Positif",
    "neutral": "Netral",
    "negative": "Negatif",
}


class CampusCareAgent:
    """
    Agen NLP untuk memantau mutu layanan kampus dan melakukan triase keluhan mahasiswa
    menggunakan pre-trained model IndoBERT.
    """

    def __init__(self, model_name: str = MODEL_NAME):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def analisis_sentimen(self, teks: str) -> tuple[str, float]:
        """Memprediksi sentimen (Positif, Netral, Negatif) dan skor keyakinan (%)."""
        inputs = self.tokenizer(
            teks,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)
            pred_idx = torch.argmax(probs, dim=-1).item()
            skor = probs[0][pred_idx].item() * 100

        raw_label = self.model.config.id2label[pred_idx]
        sentimen = LABEL_MAP.get(raw_label, raw_label)
        return sentimen, round(skor, 1)

    def get_wordpiece_details(self, teks: str) -> dict:
        """Mengembalikan detail tokenisasi WordPiece (token, subword ##, dan token IDs)."""
        tokens = self.tokenizer.tokenize(teks)
        token_ids = self.tokenizer.convert_tokens_to_ids(tokens)
        subwords = [t for t in tokens if t.startswith("##")]
        return {
            "tokens": tokens,
            "token_ids": token_ids,
            "subwords": subwords,
        }

    def deteksi_aspek_dan_divisi(self, teks: str) -> tuple[str, str]:
        """Menentukan aspek layanan dan divisi kampus tujuan berdasarkan konteks teks."""
        t = teks.lower()

        if any(k in t for k in [
            "siakad", "edlink", "server", "wifi", "internet", "login", "masuk",
            "akun", "sandi", "password", "error", "eror", "bug", "down",
            "lemot", "loading", "keluar sendiri", "force close", "aplikasi", "sistem", "web"
        ]):
            return "Sistem & Teknis", "Bagian IT / PTIPD"

        if any(k in t for k in [
            "ac", "kelas", "ruang", "gedung", "toilet", "wc", "parkir",
            "kursi", "proyektor", "lab", "laboratorium", "perpus", "perpustakaan", "kantin"
        ]):
            return "Sarana & Prasarana", "Bagian Sarana & Prasarana"

        if any(k in t for k in [
            "ukt", "bayar", "pembayaran", "tagihan", "keuangan", "va", "bank", "beasiswa", "cicil"
        ]):
            return "Administrasi & Keuangan", "Bagian Keuangan (BAK)"

        if any(k in t for k in [
            "krs", "khs", "nilai", "jadwal", "absen", "presensi", "tugas",
            "kuis", "ujian", "uts", "uas", "dosen", "kuliah", "matkul", "skripsi", "surat"
        ]):
            return "Layanan Akademik", "Bagian Akademik (BAAK)"

        return "Umum & Layanan", "Unit Layanan Terpadu (Helpdesk)"

    def ada_indikasi_kendala(self, teks: str) -> bool:
        """Mendeteksi kata kunci gangguan/kerusakan untuk menangkap laporan sopan yang bersentimen Netral."""
        t = teks.lower()
        kata_kendala = [
            "error", "eror", "down", "rusak", "mati", "tidak bisa", "ga bisa",
            "gak bisa", "gabisa", "gagal", "bug", "hilang", "lemot", "lambat",
            "kendala", "masalah", "perbaiki", "force close", "keluar sendiri", "belum berubah"
        ]
        return any(k in t for k in kata_kendala)

    def tentukan_keputusan(
        self, sentimen: str, confidence: float, aspek: str, divisi: str, ticket_id: str, teks: str = ""
    ) -> dict:
        """Menghasilkan prioritas, tindakan otonom, dan balasan otomatis agen."""
        indikasi_kendala = self.ada_indikasi_kendala(teks)

        if sentimen == "Negatif":
            prioritas = "Tinggi" if confidence >= 85 else "Sedang"
            tindakan = f"Buat tiket keluhan ({prioritas}) -> Teruskan otomatis ke {divisi}"
            status = "Open"
            respon = (
                f"Terima kasih atas laporannya. Keluhan Anda terkait **{aspek}** telah dicatat "
                f"dengan nomor tiket **{ticket_id}** (Prioritas: **{prioritas}**) dan langsung "
                f"diteruskan ke **{divisi}** untuk segera ditindaklanjuti."
            )
        elif sentimen == "Netral" and indikasi_kendala:
            prioritas = "Sedang"
            tindakan = f"Buat tiket perbaikan (laporan sopan terdeteksi kendala) -> Teruskan ke {divisi}"
            status = "Open"
            respon = (
                f"Terima kasih atas laporan Anda yang disampaikan dengan baik. Kendala terkait **{aspek}** "
                f"telah dicatat dengan nomor tiket **{ticket_id}** (Prioritas: **{prioritas}**) "
                f"dan diteruskan ke **{divisi}** untuk segera diperiksa."
            )
        elif sentimen == "Netral":
            prioritas = "Rendah"
            tindakan = f"Arahkan pertanyaan/saran ke antrean informasi {divisi}"
            status = "Menunggu Respon"
            respon = (
                f"Terima kasih telah menghubungi CampusCare. Pesan Anda terkait **{aspek}** "
                f"telah diteruskan ke layanan informasi **{divisi}** (Ref: **{ticket_id}**)."
            )
        else:
            prioritas = "Normal"
            tindakan = f"Catat sebagai apresiasi positif pada indeks mutu {divisi}"
            status = "Selesai"
            respon = (
                f"Terima kasih atas apresiasi positif Anda terhadap layanan **{aspek}**! "
                f"Masukan Anda telah dicatat dalam laporan mutu **{divisi}** (Ref: **{ticket_id}**)."
            )

        return {
            "prioritas": prioritas,
            "tindakan_agent": tindakan,
            "status": status,
            "respon_otomatis": respon,
        }

    def proses_laporan(self, teks: str, pelapor: str = "Mahasiswa", nomor_urut: int = 1) -> dict:
        """Menjalankan alur lengkap Agent: Perception -> Reasoning (IndoBERT) -> Action."""
        waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ticket_id = f"TKT-{datetime.now().strftime('%Y%m')}-{nomor_urut:03d}"

        sentimen, confidence = self.analisis_sentimen(teks)
        aspek, divisi = self.deteksi_aspek_dan_divisi(teks)
        keputusan = self.tentukan_keputusan(sentimen, confidence, aspek, divisi, ticket_id, teks)

        return {
            "ticket_id": ticket_id,
            "waktu": waktu,
            "pelapor": pelapor.strip() if pelapor.strip() else "Mahasiswa (Anonim)",
            "teks_laporan": teks.strip(),
            "sentimen": sentimen,
            "confidence": confidence,
            "aspek": aspek,
            "divisi_tujuan": divisi,
            "prioritas": keputusan["prioritas"],
            "tindakan_agent": keputusan["tindakan_agent"],
            "status": keputusan["status"],
            "respon_otomatis": keputusan["respon_otomatis"],
            "tindak_lanjut_divisi": (
                "Dicatat sebagai apresiasi mutu layanan."
                if sentimen == "Positif"
                else "Menunggu tindak lanjut dari divisi terkait."
            ),
        }


def buat_rekomendasi_mutu(df_tiket: pd.DataFrame) -> tuple[str, str]:
    """Menghasilkan peringatan & rekomendasi mutu layanan otomatis berdasarkan tiket aktif."""
    if df_tiket.empty:
        return "info", "Belum ada data laporan yang masuk untuk dianalisis."

    keluhan_aktif = df_tiket[
        (df_tiket["sentimen"] == "Negatif") & (df_tiket["status"] != "Selesai")
    ]
    if keluhan_aktif.empty:
        return "success", "Seluruh keluhan mahasiswa saat ini telah selesai ditindaklanjuti."

    top_divisi = keluhan_aktif["divisi_tujuan"].value_counts().idxmax()
    jml_top = int(keluhan_aktif["divisi_tujuan"].value_counts().max())
    persen = round((jml_top / len(keluhan_aktif)) * 100, 1)

    pesan = (
        f"**Peringatan Mutu Layanan:** Divisi **{top_divisi}** saat ini memiliki keluhan aktif "
        f"terbanyak (**{jml_top} tiket belum selesai** atau **{persen}%** dari total keluhan aktif). "
        f"Disarankan koordinasi percepatan penanganan dengan pimpinan **{top_divisi}**."
    )
    return "warning", pesan


def inisialisasi_riwayat_awal(path_tiket: str, path_scraping: str, jumlah_sampel: int = 25) -> pd.DataFrame:
    """
    Membuat data riwayat awal dari sampel dataset primer hasil scraping Play Store
    agar dashboard langsung terisi data nyata saat pertama kali dibuka.
    """
    if os.path.exists(path_tiket):
        df_existing = pd.read_csv(path_tiket)
        if "tindak_lanjut_divisi" not in df_existing.columns:
            df_existing["tindak_lanjut_divisi"] = df_existing["sentimen"].apply(
                lambda s: "Dicatat sebagai apresiasi mutu layanan."
                if s == "Positif"
                else "Menunggu tindak lanjut dari divisi terkait."
            )
            df_existing.to_csv(path_tiket, index=False, encoding="utf-8-sig")
        return df_existing

    os.makedirs(os.path.dirname(path_tiket), exist_ok=True)
    kolom = [
        "ticket_id", "waktu", "pelapor", "teks_laporan", "sentimen",
        "confidence", "aspek", "divisi_tujuan", "prioritas",
        "tindakan_agent", "status", "respon_otomatis", "tindak_lanjut_divisi"
    ]

    if not os.path.exists(path_scraping):
        df_kosong = pd.DataFrame(columns=kolom)
        df_kosong.to_csv(path_tiket, index=False, encoding="utf-8-sig")
        return df_kosong

    df_src = pd.read_csv(path_scraping)
    # Ambil sampel seimbang dari data primer hasil scraping
    sampel_list = []
    for label, n in [("Negatif", 14), ("Positif", 8), ("Netral", 3)]:
        sub = df_src[df_src["sentimen"] == label]
        if len(sub) > 0:
            sampel_list.append(sub.sample(n=min(n, len(sub)), random_state=42))

    df_sample = pd.concat(sampel_list, ignore_index=True).head(jumlah_sampel)

    divisi_map = {
        "Sistem & Teknis": "Bagian IT / PTIPD",
        "Layanan Akademik": "Bagian Akademik (BAAK)",
        "Administrasi & Keuangan": "Bagian Keuangan (BAK)",
        "Umum & Antarmuka": "Unit Layanan Terpadu (Helpdesk)",
    }

    rows = []
    for idx, row in df_sample.iterrows():
        ticket_id = f"TKT-202612-{idx + 1:03d}"
        sentimen = row["sentimen"]
        aspek = row["aspek"]
        divisi = divisi_map.get(aspek, "Unit Layanan Terpadu (Helpdesk)")
        prioritas = "Tinggi" if sentimen == "Negatif" else ("Rendah" if sentimen == "Netral" else "Normal")
        status = "Open" if sentimen == "Negatif" else ("Menunggu Respon" if sentimen == "Netral" else "Selesai")

        if sentimen == "Negatif":
            tindakan = f"Buat tiket keluhan ({prioritas}) -> Teruskan otomatis ke {divisi}"
            respon = f"Keluhan terkait {aspek} telah diteruskan ke {divisi} (Tiket: {ticket_id})."
        elif sentimen == "Netral":
            tindakan = f"Arahkan pertanyaan/saran ke antrean informasi {divisi}"
            respon = f"Pesan terkait {aspek} diteruskan ke layanan informasi {divisi}."
        else:
            tindakan = f"Catat sebagai apresiasi positif pada indeks mutu {divisi}"
            respon = f"Terima kasih atas apresiasi positif untuk {divisi}."

        rows.append({
            "ticket_id": ticket_id,
            "waktu": str(row.get("tanggal", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))),
            "pelapor": str(row.get("username", "Mahasiswa")),
            "teks_laporan": str(row["teks_ulasan"]),
            "sentimen": sentimen,
            "confidence": 95.0,
            "aspek": aspek,
            "divisi_tujuan": divisi,
            "prioritas": prioritas,
            "tindakan_agent": tindakan,
            "status": status,
            "respon_otomatis": respon,
            "tindak_lanjut_divisi": (
                "Dicatat sebagai apresiasi mutu layanan."
                if sentimen == "Positif"
                else "Menunggu tindak lanjut dari divisi terkait."
            ),
        })

    df_tiket = pd.DataFrame(rows, columns=kolom)
    df_tiket.to_csv(path_tiket, index=False, encoding="utf-8-sig")
    return df_tiket
