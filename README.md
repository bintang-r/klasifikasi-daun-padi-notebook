# Klasifikasi Penyakit Daun Padi (Notebook Analisis Google Colab)

Repository ini berisi notebook Google Colab untuk proyek:
**Klasifikasi Penyakit Daun Padi Berbasis Citra Digital Menggunakan Ekstraksi Fitur MobileNetV2 dan Algoritma Naive Bayes**

Notebook ini mengolah dataset bersih **`hasil_seleksi.zip` (`19.165` citra)** hasil tahap filterisasi, melakukan ekstraksi fitur MobileNetV2 (`1.280` dimensi), membandingkan 7 varian Naive Bayes, mengkalibrasi **HSV Severity** dan **OOD Gate**, serta mengekspor **`rust_desktop_bundle.zip`** yang dijalankan secara **100% offline & real-time** di aplikasi desktop Rust (**OryzaLab**).

---

## 1. Hubungan Ekosistem 4 Repository (End-to-End Pipeline)

![Arsitektur End-to-End Ekosistem 4 Repository](docs/charts/08_pipeline_ekosistem_4_repo.png)

1. **[`bintang-r/seleksi-dataset-daun-padi`](https://github.com/bintang-r/seleksi-dataset-daun-padi)** — Pembersihan awal berbasis Laplacian dan penyeimbangan 1:1 (`Berpenyakit` vs `Sehat`).
2. **[`bintang-r/pcd-multimetric-blur-filter-laplacian-tenengrad-fft-coherence`](https://github.com/bintang-r/pcd-multimetric-blur-filter-laplacian-tenengrad-fft-coherence)** — Aplikasi desktop filterisasi 6-metrik + deduplikasi MD5/dHash yang menyaring **44.846 citra** menjadi **19.165 citra bersih** (`hasil_seleksi.zip`, hemat `3.131,68 MB` duplikat).
3. **[`bintang-r/klasifikasi-daun-padi-notebook`](https://github.com/bintang-r/klasifikasi-daun-padi-notebook)** *(Repo ini)* — Pelatihan, evaluasi, dan ekspor artefak ONNX + JSON.
4. **[`bintang-r/klasifikasi-daun-padi-desktop`](https://github.com/bintang-r/klasifikasi-daun-padi-desktop)** — Aplikasi desktop native Rust (Tauri v2) **OryzaLab** yang menjalankan inferensi offline dengan paritas numerik `< 1e-6`.

![Ringkasan Filterisasi dan Performa Test Set](docs/charts/09_ringkasan_filterisasi_dan_performa.png)

---

## 2. Isi Repository

- `klasifikasi_penyakit_daun_padi_mobilenetv2_naive_bayes.ipynb` — Notebook utama siap unggah ke Google Colab.
- `docs/charts/` — Grafik hasil analisis lengkap (`01` s.d. `09`) untuk laporan dan dokumentasi.
- `sample_images/` — Sampel citra uji dari folder `Downloads` (12 citra) dan `Dataset Citra Digital` (10 citra representatif per kelas/status).

---

## 3. Cara Kerja & Rumus Matematika di Dalam Notebook

### A. Pra-pemrosesan & Ekstraksi Fitur MobileNetV2
Setiap citra di-resize ke $224 \times 224$ RGB dan dinormalisasi dengan statistik ImageNet:

$$x_{\text{norm}, c} = \frac{I_c / 255.0 - \mu_c}{\sigma_c}, \quad \mu = [0.485, 0.456, 0.406], \quad \sigma = [0.229, 0.224, 0.225]$$

Selanjutnya *backbone* **MobileNetV2** (pretrained ImageNet, tanpa *classifier head*) melakukan *Global Average Pooling* menghasilkan vektor fitur $\mathbf{f} \in \mathbb{R}^{1280}$, lalu diekspor ke **`mobilenetv2_features.onnx`** (opset 17) dan diverifikasi terhadap PyTorch.

### B. StandardScaler, Reduksi Dimensi PCA, & Seleksi 7 Varian Naive Bayes
Notebook membandingkan **7 varian** pada split `Train (13.415)` / `Val (2.875)` / `Test (2.875)`:
1. `0. Baseline (Majority Class)` → Val Acc `32.66%`
2. `1. GaussianNB (Raw 1280)` → Val Acc `47.65%`
3. `2. StandardScaler + GaussianNB` → Val Acc `47.65%`
4. **`3. StandardScaler + PCA(64) + GNB`** → **Val Acc `53.81%`, Macro F1 `50.32%` (Terpilih)**
5. `4. StandardScaler + PCA(128) + GNB` → Val Acc `50.57%`
6. `5. StandardScaler + PCA(256) + GNB` → Val Acc `48.17%`
7. `6. StandardScaler + PCA(384) + GNB` → Val Acc `45.22%`

Transformasi vektor fitur pada model terpilih:

$$\mathbf{z}_1 = \frac{\mathbf{f} - \boldsymbol{\mu}_{\text{s1}}}{\boldsymbol{\sigma}_{\text{s1}}}, \quad \mathbf{p} = (\mathbf{z}_1 - \boldsymbol{\mu}_{\text{pca}}) W_{\text{pca}}^T \in \mathbb{R}^{64}, \quad \mathbf{z} = \frac{\mathbf{p} - \boldsymbol{\mu}_{\text{s2}}}{\boldsymbol{\sigma}_{\text{s2}}}$$

### C. Gaussian Naive Bayes, Tuning `var_smoothing`, & Log-Sum-Exp
Probabilitas posterior tiap kelas $C_k$ dihitung dengan asumsi independensi kondisional Gaussian:

$$\ln P(C_k \mid \mathbf{z}) \propto \ln P(C_k) - \frac{1}{2} \sum_{j=1}^{64} \left[ \ln\left(2\pi (\sigma_{k,j}^2 + \epsilon)\right) + \frac{(z_j - \mu_{k,j})^2}{\sigma_{k,j}^2 + \epsilon} \right]$$

Regularisasi varians $\epsilon = \text{var\_smoothing} \cdot \max(\text{var})$ diuji pada rentang $10^{-9}$ s.d. $10^{-1}$ dan mencapai performa puncak pada **`var_smoothing = 1e-02`**, dengan **5-Fold Stratified CV Akurasi `55.81% ± 0.70%`**, **Test Accuracy `57.39%`** (95% CI `55.58%–59.24%`), **Macro F1 `55.12%`**, dan **Macro ROC-AUC `0.8511`**.

### D. Kalibrasi Keparahan HSV & OOD Gate (Persentil ke-1,5%)
- **Keparahan HSV:** $\text{Severity (\%)} = \frac{N_{\text{lesi}}}{N_{\text{hijau}} + N_{\text{lesi}}} \times 100\%$ (`Ringan < 10%`, `Sedang 10%–30%`, `Berat >= 30%`).
- **OOD Gate:** Dikalibrasi pada **persentil ke-1,5% Validation Set** menghasilkan ambang `Min Cosine Sim = 0.6501`, `Min Log-Likelihood = -205.25`, `Max RMS Mahalanobis = 1.4055`, dan `Min Leaf Ratio HSV = 5.0%` — menolak **100%** sampel non-padi sintetis sambil menerima **97,22%** citra daun padi asli.

---

## 4. Grafik Hasil Analisis (Google Colab)

| Distribusi Dataset (`19.165` Citra) | Sampel Citra per Kelas |
| :---: | :---: |
| ![Distribusi Dataset](docs/charts/01_distribusi_dataset.png) | ![Sampel Citra](docs/charts/02_sampel_citra_per_kelas.png) |

| Kalibrasi Keparahan HSV | Perbandingan Model & Tuning `var_smoothing` |
| :---: | :---: |
| ![Kalibrasi HSV](docs/charts/03_kalibrasi_hsv_keparahan.png) | ![Perbandingan Model](docs/charts/04_perbandingan_model_dan_tuning.png) |

| Confusion Matrix Test Set (`2.875` Citra) | Kurva ROC-AUC & Proyeksi PCA 2D |
| :---: | :---: |
| ![Confusion Matrix](docs/charts/05_confusion_matrix.png) | ![ROC dan PCA 2D](docs/charts/06_roc_dan_pca2d.png) |

| Kalibrasi OOD Detector (Penolak Non-Padi) |
| :---: |
| ![Kalibrasi OOD](docs/charts/07_kalibrasi_ood_bukan_padi.png) |

---

## 5. Cara Menjalankan di Google Colab

1. Unggah `hasil_seleksi.zip` ke Google Drive Anda (misalnya `MyDrive/CITRA_DIGITAL/hasil_seleksi.zip`).
2. Buka [Google Colab](https://colab.research.google.com/) → **File → Upload notebook** → pilih `klasifikasi_penyakit_daun_padi_mobilenetv2_naive_bayes.ipynb`.
3. Aktifkan GPU: **Runtime → Change runtime type → T4 GPU**.
4. Pada **Cell 1**, sesuaikan `GDRIVE_ZIP_PATH`, `GDRIVE_OUTPUT_DIR`, dan `SKEMA_KELAS` (`6_kelas` atau `10_kelas`).
5. Jalankan semua sel (**Runtime → Run all**). Hasil `rust_desktop_bundle.zip` siap langsung diimpor ke **OryzaLab Desktop**.
