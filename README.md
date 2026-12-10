# Klasifikasi Penyakit Daun Padi (Notebook Analisis Google Colab)

Repository ini berisi notebook Google Colab untuk proyek:
**Klasifikasi Penyakit Daun Padi Berbasis Citra Digital Menggunakan Ekstraksi Fitur MobileNetV2 dan Algoritma Naive Bayes**

Notebook ini melakukan analisis lengkap dataset citra daun padi (`hasil_seleksi.zip`, ~19.165 citra) sekaligus mengekspor artefak model yang siap dijalankan secara **real-time & offline** pada **Aplikasi Desktop Rust (Tauri v2)**.

## Isi Repository
- `klasifikasi_penyakit_daun_padi_mobilenetv2_naive_bayes.ipynb` — Notebook utama siap unggah ke Google Colab.

## Cara Menjalankan di Google Colab
1. Unggah file `hasil_seleksi.zip` ke Google Drive Anda (misalnya di `MyDrive/CITRA_DIGITAL/hasil_seleksi.zip`).
2. Buka [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → pilih `klasifikasi_penyakit_daun_padi_mobilenetv2_naive_bayes.ipynb`.
3. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
4. Pada **Cell 1 (Konfigurasi Lokasi Google Drive & Parameter Eksperimen)**, isi:
   - `GDRIVE_ZIP_PATH`: lokasi file `hasil_seleksi.zip` di Google Drive Anda.
   - `GDRIVE_OUTPUT_DIR`: folder tujuan penyimpanan hasil model, grafik, dan bundle Rust di Google Drive.
   - `SKEMA_KELAS`: `6_kelas` (default: 5 penyakit + 1 kelas `Sehat` gabungan) atau `10_kelas`.
5. Jalankan semua sel (**Runtime → Run all**).

## Artefak Keluaran untuk Aplikasi Desktop Rust
Setelah notebook selesai dijalankan, folder `GDRIVE_OUTPUT_DIR` akan berisi:
- `rust_desktop_bundle.zip` *(paket siap pindah ke aplikasi desktop Rust)* yang berisi:
  - `mobilenetv2_features.onnx` — Model MobileNetV2 Feature Extractor (`224×224 → 1.280 fitur`) terverifikasi ONNX Runtime.
  - `naive_bayes_model.json` — Bobot pipeline terbaik (`StandardScaler`, `PCA` bila terpilih, `GaussianNB`), parameter kalibrasi keparahan **HSV**, parameter **OOD Detector** (penolak objek bukan daun padi), serta sampel verifikasi paritas 1:1.
  - `evaluation_report.json` — Seluruh angka metrik, perbandingan model, Confusion Matrix, kurva ROC, scatter PCA 2D, dan evaluasi OOD untuk dashboard grafik di aplikasi desktop.
- `plots/` — Grafik PNG resolusi tinggi (`01` s.d. `07`) untuk kebutuhan laporan.
- `features_mobilenetv2_<skema>.npz` — Cache matriks fitur 1.280 dimensi agar eksperimen ulang tidak perlu mengekstrak citra dari awal.
