import os
import pandas as pd
from google_play_scraper import Sort, reviews, search

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    app_id = "id.co.sevima.edlink"
    print(f"Mengambil ulasan mahasiswa dari aplikasi {app_id}...")
    result, _ = reviews(
        app_id,
        lang="id",
        country="id",
        sort=Sort.NEWEST,
        count=1000
    )

    data = []
    for r in result:
        score = r.get("score", 0)
        content = (r.get("content") or "").strip()
        # Filter ulasan yang terlalu pendek (< 3 kata) agar berkualitas untuk NLP
        if len(content.split()) < 3:
            continue

        if score <= 2:
            sentimen = "Negatif"
        elif score >= 4:
            sentimen = "Positif"
        else:
            sentimen = "Netral"

        # Kategorisasi aspek sederhana sebagai referensi awal
        teks_lower = content.lower()
        if any(k in teks_lower for k in ["login", "masuk", "akun", "password", "sandi", "error", "bug", "keluar", "force close", "lemot", "lambat", "server", "down", "loading"]):
            aspek = "Sistem & Teknis"
        elif any(k in teks_lower for k in ["absen", "presensi", "jadwal", "krs", "khs", "nilai", "tugas", "kuis", "ujian", "materi", "dosen", "kuliah"]):
            aspek = "Layanan Akademik"
        elif any(k in teks_lower for k in ["ukt", "bayar", "tagihan", "pembayaran", "keuangan", "va", "bank"]):
            aspek = "Administrasi & Keuangan"
        else:
            aspek = "Umum & Antarmuka"

        data.append({
            "review_id": r.get("reviewId"),
            "tanggal": r.get("at"),
            "username": r.get("userName"),
            "rating": score,
            "teks_ulasan": content,
            "aspek": aspek,
            "sentimen": sentimen
        })

    df = pd.DataFrame(data)
    output_all = os.path.join(base_dir, "dataset_primer_ulasan_kampus_lengkap.csv")
    df.to_csv(output_all, index=False, encoding="utf-8-sig")
    print(f"Berhasil menyimpan {len(df)} ulasan ke {output_all}")

    # Buat juga versi biner (Positif & Negatif) yang seimbang untuk klasifikasi
    df_binary = df[df["sentimen"].isin(["Positif", "Negatif"])].copy()
    output_binary = os.path.join(base_dir, "dataset_primer_ulasan_kampus_positif_negatif.csv")
    df_binary.to_csv(output_binary, index=False, encoding="utf-8-sig")
    print(f"Berhasil menyimpan {len(df_binary)} ulasan (Positif/Negatif) ke {output_binary}")
    print("\nDistribusi Sentimen:")
    print(df["sentimen"].value_counts())
    print("\nDistribusi Aspek:")
    print(df["aspek"].value_counts())

if __name__ == "__main__":
    main()
