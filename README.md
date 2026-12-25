# CampusCare Agent

Sistem Pemantauan Mutu dan Triase Keluhan Layanan Kampus Berbasis IndoBERT.

---

## Deskripsi Proyek

**CampusCare Agent** adalah aplikasi _NLP Agent_ untuk membantu pihak kampus menyortir laporan, keluhan, pertanyaan, dan apresiasi mahasiswa secara otomatis hingga tahap tindak lanjut oleh divisi terkait.

### Alur Kerja Sistem

1. **Input (Perception):** Mahasiswa mengirim laporan melalui Portal Mahasiswa, atau admin mengunggah kumpulan ulasan mahasiswa (CSV).
2. **Pemrosesan NLP (Reasoning):** Teks dipecah menggunakan _WordPiece Tokenizer_ dan dianalisis sentimennya (`Positif`, `Netral`, `Negatif`) memakai pre-trained model **IndoBERT** (`mdhugol/indonesia-bert-sentiment-classification`).
3. **Keputusan & Tindak Lanjut (Action):**
   - Laporan **Negatif** (atau laporan sopan yang terdeteksi mengandung kendala teknis/fasilitas) otomatis dibuatkan nomor tiket dan diteruskan ke divisi tujuan (`Bagian IT / PTIPD`, `Bagian Sarana & Prasarana`, `Bagian Akademik (BAAK)`, atau `Bagian Keuangan (BAK)`).
   - Staf divisi menindaklanjuti tiket dan menulis catatan solusi pada **Portal Divisi**, yang kemudian dapat dilacak langsung oleh mahasiswa melalui nomor tiketnya.
   - **Dashboard Mutu** menampilkan statistik laporan serta peringatan otomatis terhadap divisi dengan keluhan aktif terbanyak.

---

## Struktur Folder

```text
CampusCare-Agent/
├── app.py                                   # Aplikasi web Streamlit
├── agent.py                                 # Logika inti IndoBERT, routing divisi, dan tiket
├── requirements.txt                         # Daftar library Python
├── .gitignore
├── README.md
├── data/
│   └── riwayat_tiket.csv                    # Penyimpanan riwayat tiket dan tindak lanjut divisi
├── scraping/
│   ├── scrape_playstore.py                  # Script scraping Google Play Store (SEVIMA EdLink)
│   ├── Scraping_PlayStore_Data_Primer.ipynb # Notebook proses scraping
│   └── dataset_primer_ulasan_kampus.csv     # Dataset primer hasil scraping
└── notebooks/
    └── eksperimen_indobert_wordpiece.ipynb  # Notebook eksperimen WordPiece & IndoBERT
```

---

## Cara Menjalankan Secara Lokal

1. Clone repositori dan masuk ke folder proyek:
   ```bash
   git clone <url-repo-github-anda>
   cd CampusCare-Agent
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## Sumber Pre-trained Model

- **IndoBERT Sentiment Classification:** [mdhugol/indonesia-bert-sentiment-classification](https://huggingface.co/mdhugol/indonesia-bert-sentiment-classification)
- **IndoBERT Base Model:** [indobenchmark/indobert-base-p1](https://huggingface.co/indobenchmark/indobert-base-p1)

---

- **Nama:** Muhammad Fauzan Ashshidiq
- **NIM:** 1237050051
