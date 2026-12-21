# Kerangka Naskah Video Presentasi (10–15 menit)

Target durasi total: ±13 menit. Rekam layar notebook Colab dan aplikasi Streamlit, wajah boleh di pojok.

| # | Bagian | Durasi | Tampilkan di layar |
|---|---|---|---|
| 1 | Pembukaan | 0:45 | Judul notebook |
| 2 | Latar belakang & data | 1:15 | Bagian 1.1 (head, info) |
| 3 | Temuan kualitas data & imbalance | 2:30 | Bagian 1.2–1.4 |
| 4 | Insight EDA & korelasi | 1:30 | Heatmap, grafik tingkat retur |
| 5 | Preprocessing & anti-leakage | 2:00 | Bagian 3 (tabel preprocessing, Pipeline, SMOTE) |
| 6 | Tiga kategori model | 0:45 | Tabel model di awal notebook |
| 7 | Evaluasi 9 model & model terbaik | 2:15 | Bagian 5 (tabel, grafik, analisis) |
| 8 | Feature importance | 1:00 | Bagian 5.4 |
| 9 | Demo Streamlit Cloud | 1:45 | Aplikasi online |
| 10 | Penutup | 0:30 | Kesimpulan |

---

### 1. Pembukaan (0:45)
"Halo, saya Daffa Naufal Athallah. Di video ini saya mempresentasikan Capstone Project Bimbingan Karir Data Science: prediksi pengajuan retur pesanan e-commerce. Saya akan membahas EDA, preprocessing, perbandingan 9 model, model terbaik, lalu demo aplikasi Streamlit."

### 2. Latar belakang & data (1:15)
- Retur menimbulkan biaya kirim balik, penanganan ulang, dan beban layanan pelanggan. Jika pesanan berisiko retur dikenali lebih awal, perusahaan bisa bertindak sebelum retur terjadi.
- Dataset: 25.000 pesanan, 27 kolom. Target `return_requested`: 1 = retur, 0 = tidak.
- Tunjukkan `info()`: banyak kolom angka tersimpan sebagai teks. Ini tanda awal data kotor.

### 3. Temuan kualitas data & imbalance (2:30)
- **Missing value**: NaN terbesar di `product_certification` (95%), `return_reason` (75%), `origin_zone_code` (40%). Ditambah placeholder `?`, `-`, `tidak diisi` yang tidak terdeteksi `isna()`.
- **Duplikat**: 5.842 baris (23%) identik kecuali `order_id`. Bahaya: salinan bisa masuk ke train dan test sekaligus.
- **Kategori tidak konsisten**: `order_priority` punya 23 variasi tulisan untuk 4 kategori.
- **Nilai tidak wajar**: `customer_rating` 150, 200, 999; `warehouse_processing_hours` negatif dan ribuan jam.
- **Format salah**: `Oct-49` adalah rentang 10-49 yang rusak oleh Excel; `account_age_months` campur `5`, `5 months`, `<1`, `>20`.
- **Data leakage**: `return_reason` hanya ada setelah retur diajukan (terisi pada 87% retur). Kolom ini "mengintip jawaban".
- **Imbalance**: 75% tidak retur, 25% retur (3:1). Accuracy menyesatkan, jadi metrik utama F1 kelas retur.

### 4. Insight EDA & korelasi (1:30)
- `support_contact_count` paling kuat (r 0,53): 0 kontak ±6% retur, 3 kontak ±56%, 5+ kontak di atas 88%.
- Skor survei kepuasan (r -0,36), kenaikan nilai pesanan (r -0,33), dan rating (r -0,20) berhubungan negatif.
- `account_age_months` dan `estimated_monthly_spend_usd` hampir identik (r 0,98): fitur redundan.

### 5. Preprocessing & anti-leakage (2:00)
- Tiga jenis langkah: (1) pembersihan berbasis aturan (placeholder → NaN, seragamkan kategori, parsing angka, nilai tidak wajar → NaN, buang kolom leakage dan tidak relevan); (2) hapus duplikat sebelum split; (3) langkah yang belajar dari data (imputasi, IQR clipping, scaling, One-Hot Encoding, SMOTE) di dalam `Pipeline`, di-fit hanya pada data latih.
- SMOTE ada di `imblearn.Pipeline`, sehingga hanya berjalan saat fit. Data uji tetap 75:25.
- Kolom yang dibuang: `order_id`, `return_reason` (leakage), `order_date`, `origin_zone_code`, `product_certification`, `customer_city`. Sebutkan alasan singkat masing-masing.

### 6. Tiga kategori model (0:45)
- Konvensional: Logistic Regression (baseline linear, mudah diinterpretasi).
- Bagging: Random Forest (non-linear, tahan outlier, punya feature importance).
- Voting: Logistic Regression + KNN + Decision Tree dengan soft voting (menggabungkan tiga cara belajar berbeda).

### 7. Evaluasi 9 model & model terbaik (2:15)
- Direct: skor sangat tinggi (RF F1 0,92) tetapi **tidak valid** karena leakage dan duplikat. Bukti: tanpa `return_reason`, F1 RF Direct langsung turun ke 0,80.
- Preprocessing: F1 0,66–0,70, perkiraan jujur untuk pesanan baru. SMOTE menaikkan recall.
- Tuning (RandomizedSearchCV, Stratified 5-Fold, scoring F1): Voting +0,043, RF +0,023, LR tetap.
- Model terbaik: **Random Forest hasil tuning**, F1 0,712, precision 0,709, recall 0,715, accuracy 0,855. Alasan: F1 tertinggi, precision dan recall paling seimbang, accuracy tertinggi; LR recall tinggi tetapi precision hanya 0,61.

### 8. Feature importance (1:00)
- Permutation importance: `support_contact_count` (F1 turun 0,30 jika diacak), `order_amount_hike_pct`, `survey_satisfaction_score`, `customer_rating`.
- Makna bisnis: retur lebih dipengaruhi pengalaman dan kepuasan pelanggan daripada logistik. Kontak berulang ke layanan dukungan adalah sinyal peringatan dini.
- Keterbatasan: fitur ini tercatat setelah barang sampai, jadi model cocok dipakai pascapengiriman.

### 9. Demo Streamlit Cloud (1:45)
1. Buka tautan aplikasi publik.
2. Tunjukkan sidebar: model dan metriknya.
3. Klik **Contoh berisiko tinggi**, tekan **Prediksi**: tunjukkan peluang retur, tingkat risiko, rekomendasi, dan grafik fitur yang paling memengaruhi.
4. Klik **Contoh berisiko rendah**, prediksi lagi, bandingkan hasilnya.
5. Ubah satu input secara manual (misalnya jumlah kontak layanan dari 0 ke 4) untuk menunjukkan perubahan peluang.
6. Buka tab **Wawasan model** (confusion matrix, feature importance, tabel 9 model) dan sekilas tab **Prediksi massal** dengan template CSV.

### 10. Penutup (0:30)
"Kesimpulannya, kualitas data dan pencegahan leakage sangat menentukan: skor tinggi di Direct ternyata semu. Dengan Pipeline yang bersih dan tuning, Random Forest memberi F1 0,71 dengan precision dan recall yang seimbang. Terima kasih."
