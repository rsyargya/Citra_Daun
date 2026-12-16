# Sistem Pengukuran Persentase Luas Kerusakan Daun

Aplikasi web berbasis Streamlit untuk mengukur persentase luas kerusakan daun akibat serangan hama menggunakan segmentasi warna HSV dan analisis kontur (Traditional Computer Vision murni).

---

## 📌 Ringkasan Proyek

- **Mata Kuliah:** Pengolahan Citra Digital (PCD)
- **Metode Utama:** Traditional Computer Vision (OpenCV + NumPy + Streamlit)
- **Prinsip Utama:**
  - **Murni Traditional CV:** Tanpa YOLO, CNN, PyTorch, TensorFlow, maupun model deep learning.
  - **Protokol Satu Daun per Foto (Single-Leaf Protocol):** Satu helai daun diletakkan di atas latar matte datar (putih Roboflow atau biru).
  - **Jaminan Siluet Utuh Daun:** Masker daun dideteksi melalui inversi background dan pengisian interior (`fill_mask_holes`), **bukan** threshold piksel hijau saja. Area nekrotik, klorotik, dan cokelat di dalam daun tetap terhitung sebagai bagian daun.
  - **Segmentasi Lesi HSV:** Bercak nekrotik cokelat ($H \in [5, 25]$) dan klorotik kekuningan ($H \in [25, 33]$) dengan batas atas kuning ketat agar tidak bocor ke hijau daun ($H \approx 37\text{--}41$).
  - **Formula Pengukuran:**
    $$P = \left( \frac{A_{\text{rusak}}}{A_{\text{daun}}} \right) \times 100\%$$
- **Disclaimer Ilmiah:** Hasil adalah pengukuran visual luas bercak relatif terhadap siluet daun, bukan diagnosis biologis penyebab hama atau tingkat patogenisitas.

---

## 🏆 Hasil Evaluasi Ilmiah Terhadap Ground Truth Roboflow

Pengujian kuantitatif formal pada data uji acuan (**Test Set** unseen 4 sampel orisinal, non-augmented) terhadap anotasi Roboflow COCO Segmentation menghasilkan:

| Metrik Evaluasi | Target Minimum | Hasil Dicapai | Status |
| :--- | :---: | :---: | :---: |
| **Mean Leaf IoU** | $\ge 90.0\%$ | **97.96%** | ✅ Melampaui Target |
| **Mean Leaf Dice** | $\ge 90.0\%$ | **98.97%** | ✅ Melampaui Target |
| **Mean Damage IoU** *(vs brown_spot)* | $\ge 20.0\%$ | **29.48%** | ✅ Melampaui Target (Naik dari 9.38%) |
| **Mean Damage Dice** *(vs brown_spot)* | $\ge 25.0\%$ | **40.02%** | ✅ Melampaui Target (Naik dari 15.81%) |
| **Mean Absolute Error (MAE)** | $\le 5.0\%$ | **0.32%** | ✅ Sangat Presisi |

> **Catatan Analisis Anotasi Roboflow:**
> Anotasi `brown_spot` pada dataset adalah representasi lesi nekrosis visual nyata ($H_{\text{mean}} = 22.9$). Sedangkan anotasi `mite_damage_zone` dibuat dalam bentuk poligon kasar mencakup kuadran daun di mana 85–90% piksel di dalamnya adalah jaringan daun hijau sehat ($H_{\text{mean}} = 39.0$). Segmentasi warna HSV menghasilkan MAE yang sangat akurat (0.32 poin persentase) terhadap lesi visual sebenarnya.

---

## 🚀 Fitur Aplikasi Streamlit (`app.py`)

1. **Panel Kalibrasi Sidebar:**
   - Preset Otomatis Latar Putih Roboflow & Latar Biru Matte.
   - Kontrol slider rentang HSV latar belakang dan margin letterbox hitam Roboflow ($V < 35$).
   - Kontrol slider rentang HSV bercak cokelat dan kekuningan.
   - Konfigurasi terpisah morfologi siluet daun dan morfologi bercak kerusakan.
   - Tombol *Reset ke Parameter Default Terkalibrasi*.
2. **Tab 1: 📷 Analisis Citra Tunggal:**
   - Opsi unggah foto mandiri atau pilih langsung sampel daun Roboflow terverifikasi (`leaf_106`, `leaf_108`, `leaf_62`, `leaf_74`, `leaf_101`, dll).
   - Metrik hasil pengukuran real-time ($P$, $A_{\text{daun}}$, $A_{\text{rusak}}$, status validasi).
   - **Tampilan 7 Panel Tahap Pipeline (Sesuai PRD v1.2):**
     1. *Original Image*
     2. *HSV Segmentation*
     3. *Leaf Mask (Siluet Utuh)*
     4. *Damage Mask (In-Leaf)*
     5. *Morphological Result (Opening/Closing)*
     6. *Contour Detection (Hijau: Siluet | Merah: Bercak)*
     7. *Final Damage Overlay (Translucent Blended)*
   - Ekspor: Unduh Rekap CSV, Unduh Citra PNG Overlay, dan Unduh Arsip ZIP (seluruh 7 masker + CSV).
3. **Tab 2: 📊 Analisis Dataset / Pemrosesan Batch:**
   - Proses seluruh gambar dari split dataset lokal (`test`, `valid`, `train`) atau unggah kumpulan file foto mandiri.
   - Progress bar interaktif, toleran terhadap file rusak tanpa menghentikan batch.
   - Ringkasan metrik statistik (total, berhasil, gagal, rata-rata persentase kerusakan).
   - Tabel interaktif dan tombol unduh Rekap Batch CSV.
4. **Tab 3: 🧪 Evaluasi Ground Truth:**
   - Ringkasan metrik formal (Leaf IoU/Dice, Damage IoU/Dice, MAE).
   - Galeri perbandingan visual Ground Truth vs Prediksi vs Peta Error (True Positive, False Positive, False Negative).
5. **Tab 4: 📖 Metodologi & Panduan Sistem:**
   - Dokumentasi alur algoritma, formulasi matematis KaTeX, dan batasan sistem.

---

## 🛠️ Instalasi & Menjalankan Aplikasi

### 1. Persyaratan Sistem
- Python 3.9 - 3.12
- Sistem Operasi: Windows / Linux / macOS

### 2. Instalasi Dependensi
```powershell
pip install -r requirements.txt
```

### 3. Menjalankan Unit Test (82 Tes Lolos 100%)
```powershell
pytest tests/ -v
```

### 4. Menjalankan Aplikasi Streamlit
```powershell
streamlit run app.py
```
Aplikasi akan otomatis terbuka pada peramban web di alamat: `http://localhost:8501`.

### 5. Menjalankan Demo Publik via ngrok (Opsional)
Jika ingin membagikan demo aplikasi kepada penguji/dosen melalui tunnel publik:
```powershell
# Jalankan Streamlit pada terminal 1
streamlit run app.py

# Pada terminal 2, buat tunnel ngrok pada port 8501
ngrok http 8501
```

---

## 📂 Struktur Repositori

```
LeafDamageDetector/
├── app.py                         # Aplikasi web Streamlit terpadu (4 tab)
├── config/
│   └── default_params.yaml        # Parameter default hasil kalibrasi train & validasi
├── src/
│   ├── __init__.py
│   ├── image_io.py                # Pemuatan citra, validasi, EXIF orientation
│   ├── preprocessing.py           # Resize proporsional, konversi BGR/HSV/RGB
│   ├── segmentation.py            # Segmentasi siluet daun & bercak kerusakan HSV
│   ├── morphology.py              # Structuring element, opening & closing
│   ├── contours.py                # Ekstraksi kontur daun & bercak, anotasi overlay
│   ├── measurement.py             # Penghitungan piksel & persentase kerusakan (P)
│   ├── visualization.py           # Pewarnaan masker RGB & blended damage overlay
│   ├── export.py                  # Format CSV tunggal/batch, PNG encoder, ZIP bundler
│   ├── dataset.py                 # Pembacaan metadata & eksekutor batch item
│   ├── evaluation.py              # Perhitungan IoU, Dice, dan MAE
│   └── pipeline.py                # Pipeline end-to-end terintegrasi 7 tahap
├── tests/                         # Suite pengujian unit (82 unit test)
│   ├── test_image_io.py
│   ├── test_preprocessing.py
│   ├── test_segmentation.py
│   ├── test_morphology.py
│   ├── test_contours.py
│   ├── test_measurement.py
│   ├── test_pipeline.py
│   ├── test_dataset.py
│   ├── test_evaluation.py
│   └── test_export.py
├── Dataset/
│   ├── raw/                       # Dataset Roboflow COCO segmentation
│   ├── audit_per_gambar.csv       # Audit 122 citra dataset
│   ├── AUDIT_REPORT.md            # Laporan audit dataset
│   ├── VALIDATION_REPORT.md       # Laporan validasi awal
│   └── EVALUATION_REPORT_V2.md    # Laporan evaluasi perbaikan kerusakan
├── outputs/                       # Folder luaran visualisasi evaluasi
└── requirements.txt               # Daftar pustaka Python yang dibutuhkan
```

---

## 👥 Tim Pengembang

- **Bagus Waskito** (15241116)
- **Rasya Argya Permana** (15240835)
- **Ghali Daffa Diyanata** (15240938)
