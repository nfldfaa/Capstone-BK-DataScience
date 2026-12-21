# Prediksi Pengajuan Retur Pesanan E-Commerce

Capstone Project Bimbingan Karir Data Science 2026/2027.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nfldfaa/Capstone-BK-DataScience/blob/main/Capstone_BK_DS_Prediksi_Retur.ipynb)
Membangun model klasifikasi untuk memprediksi apakah sebuah pesanan e-commerce akan **diajukan retur** (`return_requested`), membandingkan 9 model (3 kategori × 3 skenario), lalu men-deploy model terbaik ke Streamlit Cloud.

## Isi repositori

| File / folder | Keterangan |
|---|---|
| `Capstone_BK_DS_Prediksi_Retur.ipynb` | Notebook lengkap: EDA, Direct Modeling, Preprocessing, Tuning, perbandingan 9 model, feature importance, penyimpanan model |
| `capstone_retur.py` | Versi skrip Python dari notebook (isi dan hasil sama), bisa dijalankan langsung dengan `python capstone_retur.py` |
| `app.py` | Aplikasi Streamlit (form prediksi, prediksi massal CSV, wawasan model, kamus fitur) |
| `retur_utils.py` | Fungsi pembersihan data dan transformer kustom, dipakai bersama oleh notebook dan aplikasi |
| `model/model_retur.joblib` | Pipeline model terbaik (preprocessing + model) |
| `model/metadata.json` | Metrik, parameter, feature importance, dan pilihan nilai input |
| `data/BK_DS_Ecommerce_Return.csv` | Dataset (25.000 baris, 27 kolom) |
| `docs/naskah_video.md` | Kerangka naskah video presentasi |
| `requirements-train.txt` | Dependensi untuk menjalankan notebook atau `capstone_retur.py` |
| `requirements.txt` | Dependensi untuk Streamlit Cloud (versi disamakan dengan lingkungan training) |

## Skenario eksperimen

| Kategori model | Model |
|---|---|
| Konvensional | Logistic Regression |
| Ensemble bagging | Random Forest |
| Ensemble voting | VotingClassifier (Logistic Regression + KNN + Decision Tree, soft voting) |

1. **Direct**: semua kolom dipakai, hanya konversi minimal (imputasi + ordinal encoding).
2. **Preprocessing**: pembersihan placeholder dan kategori, parsing format, nilai tidak wajar menjadi NaN, hapus duplikat, buang fitur leakage (`return_reason`) dan fitur tidak relevan, imputasi, IQR clipping, scaling, One-Hot Encoding, SMOTE. Semua langkah yang mempelajari data ada di dalam `Pipeline`.
3. **Tuning**: `RandomizedSearchCV` + `StratifiedKFold(5)` dengan metrik F1.

## Hasil

Model terbaik: **Random Forest hasil tuning** dengan F1-score 0,712, precision 0,709, recall 0,715, dan accuracy 0,855 pada data uji. Faktor paling berpengaruh: jumlah kontak ke layanan dukungan, kenaikan nilai pesanan, skor survei kepuasan, dan rating pelanggan.

## Menjalankan

**Notebook (Google Colab):** buka notebook lewat Colab lalu pilih *Runtime → Run all*. Dataset dibaca otomatis dari repositori ini.

**Notebook atau skrip di komputer / GitHub Codespaces:**
```bash
pip install -r requirements-train.txt
jupyter notebook Capstone_BK_DS_Prediksi_Retur.ipynb   # versi notebook
python capstone_retur.py                                # versi skrip, grafik tersimpan di outputs/figures/
```

**Aplikasi lokal:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

> Model `.joblib` harus dimuat dengan versi scikit-learn dan imbalanced-learn yang sama seperti saat training. Jika notebook dijalankan ulang di Colab dan model baru diunggah, unggah juga `requirements.txt` yang dihasilkan notebook.
