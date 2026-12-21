# Capstone Project Bimbingan Karir Data Science
## Prediksi Pengajuan Retur Pesanan E-Commerce

| | |
|---|---|
| **Nama** | Daffa Naufal Athallah |
| **NIM** | A12.2023.07078 |
| **Prodi** | Sistem Informasi |
| **Fakultas** | Teknologi Cerdas |
| **Kode BK** | BK-DS-07 |

## Link Luaran Proyek

| Luaran | Link |
|---|---|
| Aplikasi Streamlit | https://capstone-bk-ds-retur.streamlit.app |
| Notebook Google Colab | [Buka di Colab](https://colab.research.google.com/github/nfldfaa/Capstone-BK-DataScience/blob/main/Capstone_BK_DS_Prediksi_Retur.ipynb) |
| Video Presentasi YouTube | _menyusul_ |

## Dataset

- **Sumber:** [Kaggle - BK DS Ecommerce Return](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return)
- **File:** `data/BK_DS_Ecommerce_Return.csv` (25.000 baris, 27 kolom)
- **Target:** `return_requested` (1 = pesanan diajukan retur, 0 = tidak diajukan retur)

## Alur Pengerjaan

| No | Tahap | Isi | Lokasi |
|---|---|---|---|
| 1 | EDA | 5 baris pertama, `info()`, `describe()`; persentase missing value; audit kualitas data (duplikat, inkonsistensi kategori, nilai tidak wajar, format salah, data leakage); distribusi target; heatmap korelasi | Notebook bagian 1 |
| 2 | Direct Modeling | Semua kolom sebagai fitur, konversi minimal (imputasi + ordinal encoding), split stratified 80:20 `random_state=42`, 3 model, metrik + confusion matrix | Notebook bagian 2 |
| 3 | Modeling dengan Preprocessing | Pembersihan data, hapus duplikat, buang fitur leakage/tidak relevan, imputasi, IQR clipping, scaling, One-Hot Encoding, SMOTE (hanya data latih), semua di dalam `Pipeline` | Notebook bagian 3, `retur_utils.py` |
| 4 | Hyperparameter Tuning | `RandomizedSearchCV` + `StratifiedKFold(5)` dengan scoring F1 | Notebook bagian 4 |
| 5 | Perbandingan dan Analisis | Tabel 9 model, pengaruh preprocessing dan tuning, model terbaik, feature importance | Notebook bagian 5 |
| 6 | Deployment | Model + Pipeline disimpan ke `.joblib`, aplikasi Streamlit, deploy ke Streamlit Cloud | Notebook bagian 6, `app.py`, `ui.py`, `model/` |

**Model yang dipakai (3 kategori):**

| Kategori | Model |
|---|---|
| Konvensional | Logistic Regression |
| Ensemble Bagging | Random Forest |
| Ensemble Voting | VotingClassifier (Logistic Regression + KNN + Decision Tree, soft voting) |

## Hasil 9 Model

| Skenario | Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| Direct | Logistic Regression | 0,9132 | 0,8849 | 0,7504 | 0,8121 |
| Direct | Random Forest | 0,9636 | 0,9619 | 0,8896 | 0,9244 |
| Direct | Voting (LR+KNN+DT) | 0,9010 | 0,9304 | 0,6528 | 0,7673 |
| Preprocessing | Logistic Regression | 0,8239 | 0,6129 | 0,8017 | 0,6947 |
| Preprocessing | Random Forest | 0,8580 | 0,7607 | 0,6305 | 0,6895 |
| Preprocessing | Voting (LR+KNN+DT) | 0,8124 | 0,6055 | 0,7161 | 0,6561 |
| Tuning | Logistic Regression | 0,8233 | 0,6123 | 0,7996 | 0,6935 |
| **Tuning** | **Random Forest** | **0,8554** | **0,7091** | **0,7150** | **0,7121** |
| Tuning | Voting (LR+KNN+DT) | 0,8343 | 0,6403 | 0,7693 | 0,6989 |

- Skor Direct tinggi karena data leakage (`return_reason`) dan duplikat, sehingga tidak dipakai.
- **Model terbaik: Random Forest hasil tuning** (F1 0,712), dipilih karena F1 tertinggi dengan precision dan recall paling seimbang.
- Faktor paling berpengaruh: jumlah kontak ke layanan dukungan, kenaikan nilai pesanan, skor survei kepuasan, dan rating pelanggan.

## Struktur File

```
├── Capstone_BK_DS_Prediksi_Retur.ipynb   # Notebook lengkap (EDA sampai penyimpanan model)
├── capstone_retur.py                     # Versi skrip Python dari notebook
├── retur_utils.py                        # Fungsi pembersihan data, dipakai notebook dan aplikasi
├── app.py                                # Aplikasi Streamlit (logika model dan susunan halaman)
├── ui.py                                 # Komponen tampilan aplikasi (HTML/CSS)
├── data/
│   └── BK_DS_Ecommerce_Return.csv        # Dataset
├── model/
│   ├── model_retur.joblib                # Pipeline model terbaik
│   └── metadata.json                     # Metrik, feature importance, pilihan input form
├── requirements.txt                      # Dependensi Streamlit Cloud
└── requirements-train.txt                # Dependensi untuk menjalankan notebook/skrip
```

## Cara Menjalankan

**Notebook:** buka link Colab di atas, lalu pilih *Runtime → Run all*. Dataset dibaca otomatis dari repositori ini.

**Skrip Python:**
```bash
pip install -r requirements-train.txt
python capstone_retur.py
```

**Aplikasi Streamlit lokal:**
```bash
pip install -r requirements.txt
streamlit run app.py
```
