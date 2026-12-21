#!/usr/bin/env python
"""Capstone Bimbingan Karir Data Science - Prediksi Pengajuan Retur Pesanan E-Commerce.

Versi skrip (.py) dari notebook Capstone_BK_DS_Prediksi_Retur.ipynb. Isinya sama:
EDA -> Direct Modeling -> Preprocessing -> Tuning -> perbandingan 9 model -> simpan model.

Cara menjalankan (dari folder repositori):
    pip install -r requirements-train.txt
    python capstone_retur.py

Hasil:
    - tabel dan metrik dicetak di terminal
    - semua grafik disimpan di folder outputs/figures/
    - model/model_retur.joblib, model/metadata.json, dan requirements.txt diperbarui
"""
import os
import matplotlib
matplotlib.use("Agg")                     # tanpa jendela grafik; grafik disimpan ke file
import matplotlib.pyplot as _plt

os.makedirs("outputs/figures", exist_ok=True)
_fig_no = [0]


def _save_and_close(*args, **kwargs):
    _fig_no[0] += 1
    _plt.savefig(f"outputs/figures/gambar_{_fig_no[0]:02d}.png", bbox_inches="tight", dpi=110)
    _plt.close("all")


_plt.show = _save_and_close


def display(obj):
    """Pengganti display() Jupyter: cetak ke terminal."""
    print(obj.to_string() if hasattr(obj, "to_string") else obj)


# # Capstone Project Bimbingan Karir Data Science
# ## Prediksi Pengajuan Retur Pesanan E-Commerce
# 
# ---
# 
# **Nama** : Daffa Naufal Athallah<br>
# **NIM** : A12.2023.07078<br>
# **Prodi** : Sistem Informasi<br>
# **Fakultas** : Teknologi Cerdas<br>
# **Kode BK** : BK-DS-07
# 
# ---

# ### Tautan
# 
# 1. **[Dataset Kaggle](https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return)**<br>
#    Sumber asli dataset `BK_DS_Ecommerce_Return.csv` yang dipakai di notebook ini.
# 
# 2. **[Aplikasi Streamlit](https://capstone-bk-ds-retur.streamlit.app)**<br>
#    Aplikasi web hasil deployment model terbaik. Pengguna mengisi data pesanan, lalu aplikasi menampilkan peluang retur, tingkat risiko, dan fitur yang paling memengaruhi prediksi.
# 
# 3. **[Repositori GitHub](https://github.com/nfldfaa/Capstone-BK-DataScience)**<br>
#    Berisi seluruh kode proyek: notebook ini, aplikasi Streamlit (`app.py`), model tersimpan (`model/`), dataset, dan `requirements.txt`. Repositori ini juga menjadi sumber deployment Streamlit Cloud.
# 
# 4. **Video YouTube** (menyusul)<br>
#    Video presentasi yang menjelaskan EDA, preprocessing, evaluasi 9 model, dan demo aplikasi Streamlit.

# ### Latar Belakang
# 
# Retur menimbulkan biaya pengiriman balik, penanganan ulang barang, dan beban layanan pelanggan. Proyek ini membangun model untuk memprediksi apakah sebuah pesanan akan **diajukan retur**, agar perusahaan dapat bertindak lebih awal.
# 
# - **Dataset** : `BK_DS_Ecommerce_Return.csv` berisi 25.000 pesanan dengan 27 kolom, mencakup data pelanggan, produk, pembayaran, pengiriman, dan interaksi dengan layanan dukungan.
# - **Target** : `return_requested`, yaitu label yang akan diprediksi. Nilai **1** berarti pelanggan mengajukan retur, nilai **0** berarti tidak mengajukan retur.

# ### Alur Notebook
# 
# 1. **EDA** : eksplorasi awal, missing value, audit kualitas data, distribusi target, korelasi.
# 2. **Direct Modeling** : 3 model dilatih langsung dengan konversi minimal.
# 3. **Modeling dengan Preprocessing** : pembersihan data, encoding, scaling, penghapusan fitur leakage, dan SMOTE di dalam `Pipeline`.
# 4. **Hyperparameter Tuning** : `RandomizedSearchCV` + `StratifiedKFold`, metrik F1.
# 5. **Perbandingan 9 Model** : evaluasi, pemilihan model terbaik, dan feature importance.
# 6. **Penyimpanan Model** : untuk deployment Streamlit.
# 
# Jalankan notebook dari atas ke bawah lewat **Runtime → Run all**. Dataset dibaca otomatis dari repositori GitHub.

# ### Model yang Dipakai
# 
# - **Konvensional — Logistic Regression** : model linear yang cepat, stabil, dan mudah diinterpretasikan.
# - **Ensemble Bagging — Random Forest** : menangkap hubungan non-linear, tahan terhadap outlier, dan menyediakan feature importance.
# - **Ensemble Voting — VotingClassifier (LR + KNN + Decision Tree, soft voting)** : menggabungkan tiga model dengan cara belajar berbeda sehingga kesalahan satu model bisa ditutup model lain.

# ## 0. Persiapan

# `imbalanced-learn` dipasang untuk **SMOTE** dan Pipeline yang mendukung resampling.

# In[1]:


# Colab sudah menyediakan pandas, scikit-learn, matplotlib, dan seaborn.
# imbalanced-learn dipasang untuk SMOTE (oversampling di dalam Pipeline).


# File `retur_utils.py` berisi fungsi pembersihan data yang dipakai bersama oleh notebook dan aplikasi Streamlit, sehingga model yang disimpan bisa dimuat ulang di aplikasi.
# 
# Isi utama file ini:
# - **`clean_dataframe()`**: aturan pembersihan yang tidak mempelajari statistik apa pun dari data, yaitu mengubah placeholder (`?`, `-`, `tidak diisi`) menjadi NaN, menyeragamkan penulisan kategori, mengubah teks angka menjadi numerik (`"5 months"` → 5, `"Oct-49"` → `10-49`), mengubah nilai di luar rentang logis menjadi NaN, dan membuang kolom leakage/tidak relevan.
# - **`DataCleaner`**: membungkus `clean_dataframe()` agar bisa menjadi langkah pertama di `Pipeline`.
# - **`IQRClipper`**: memotong outlier ke batas Q1 − 1,5·IQR dan Q3 + 1,5·IQR. Batas ini **dihitung dari data latih** saat `fit`, lalu dipakai apa adanya untuk data uji.

# In[2]:




# Sel ini mengimpor library untuk olah data (`pandas`, `numpy`), visualisasi (`matplotlib`, `seaborn`), pemodelan (`sklearn`), dan penanganan imbalance (`imblearn`).
# 
# `RANDOM_STATE = 42` dipakai di semua proses acak (split, model, SMOTE, tuning) supaya hasil notebook **bisa direproduksi**: dijalankan berulang kali hasilnya tetap sama.

# In[3]:


import os, json, time, warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import sklearn, imblearn
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from sklearn.inspection import permutation_importance
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from scipy.stats import loguniform, randint

import importlib, retur_utils
importlib.reload(retur_utils)
from retur_utils import (TARGET, PLACEHOLDERS, DROP_COLS, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
                         FEATURES, CLIP_FEATURES, CANONICAL, clean_dataframe, DataCleaner, IQRClipper)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42
TEST_SIZE = 0.2
np.random.seed(RANDOM_STATE)
pd.set_option("display.max_columns", 50)
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams["figure.dpi"] = 100

print("pandas", pd.__version__, "| scikit-learn", sklearn.__version__, "| imbalanced-learn", imblearn.__version__)


# Dataset dibaca dari file lokal jika tersedia (misalnya file yang diunggah ke panel *Files* Colab). Jika tidak ada, dataset diambil langsung dari repositori GitHub, sehingga notebook tetap bisa dijalankan tanpa mengunggah apa pun.

# In[4]:


DATA_URL = "https://raw.githubusercontent.com/nfldfaa/Capstone-BK-DataScience/main/data/BK_DS_Ecommerce_Return.csv"
LOCAL_PATHS = ["data/BK_DS_Ecommerce_Return.csv", "BK_DS_Ecommerce_Return.csv"]

path = next((p for p in LOCAL_PATHS if os.path.exists(p)), DATA_URL)
df_raw = pd.read_csv(path)
print("Sumber data :", path)
print("Ukuran data :", df_raw.shape)


# # 1. Exploratory Data Analysis (EDA)
# 
# EDA bertujuan **memahami data sebelum membuat model**: seperti apa isi tiap kolom, seberapa bersih datanya, bagaimana distribusi target, dan fitur mana yang tampak berhubungan dengan retur. Temuan di bagian ini menjadi dasar semua keputusan preprocessing di bagian 3.

# ### 1.1 Eksplorasi awal: 5 baris pertama, `info()`, dan `describe()`

# **`head()`** menampilkan 5 baris pertama untuk melihat bentuk data secara langsung: nama kolom, contoh nilai, dan apakah ada isian yang aneh.

# In[5]:


print(df_raw.head())


# **`info()`** menampilkan jumlah baris, tipe data, dan jumlah nilai tidak kosong (*non-null*) per kolom. Yang perlu diperhatikan: kolom yang seharusnya angka tetapi bertipe teks (`object`/`str`), dan kolom yang jumlah *non-null*-nya kurang dari 25.000 (berarti ada nilai kosong).

# In[6]:


df_raw.info()


# **`describe()`** meringkas statistik kolom numerik: jumlah data (`count`), rata-rata (`mean`), simpangan baku (`std`), nilai minimum, kuartil (25%, 50% = median, 75%), dan nilai maksimum. Nilai minimum/maksimum yang jauh dari kuartil adalah tanda awal adanya outlier atau salah input.
# 
# Untuk kolom teks, `describe(exclude="number")` menampilkan jumlah nilai unik (`unique`), nilai yang paling sering muncul (`top`), dan frekuensinya (`freq`). Jumlah nilai unik yang terlalu banyak untuk kolom kategori adalah tanda penulisan yang tidak konsisten.

# In[7]:


print(df_raw.describe().T)


# In[8]:


print(df_raw.describe(exclude="number").T)


# **Catatan awal:**
# - Hanya 7 kolom yang bertipe numerik. Kolom yang seharusnya angka, seperti `product_weight_kg`, `account_age_months`, `promised_delivery_days`, `customer_rating`, dan `delivery_attempts`, tersimpan sebagai teks (`object`). Ini tanda ada nilai non-angka di dalamnya.
# - `warehouse_processing_hours` memiliki nilai minimum negatif dan maksimum ribuan jam, jauh dari nilai tengahnya (sekitar 12 jam).
# - `order_id` unik untuk setiap baris, sehingga tidak membawa informasi prediktif.

# ### 1.2 Identifikasi missing value

# *Missing value* adalah sel yang tidak berisi data. Jika tidak ditangani, sebagian besar model scikit-learn akan error. Langkah pertama adalah menghitung **persentase NaN per kolom** (`isna().mean() × 100`) lalu memvisualisasikannya dengan diagram batang agar kolom bermasalah langsung terlihat.

# In[9]:


missing_pct = (df_raw.isna().mean() * 100).sort_values(ascending=False)
display(missing_pct.round(2).to_frame("missing_%"))

fig, ax = plt.subplots(figsize=(11, 4.5))
missing_pct.plot(kind="bar", ax=ax, color="#e07a5f")
ax.set_title("Persentase missing value (NaN) per kolom")
ax.set_ylabel("% baris kosong")
for i, v in enumerate(missing_pct.values):
    if v > 0:
        ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=8)
plt.xticks(rotation=75, ha="right"); plt.tight_layout(); plt.show()


# NaN hanya muncul di 6 kolom. Namun, banyak kolom teks berisi **placeholder** yang sebenarnya juga berarti kosong: `"?"`, `"-"`, dan `"tidak diisi"`. Placeholder ini tidak terhitung oleh `isna()`, sehingga missing value yang sebenarnya lebih banyak.

# Sel berikut menghitung juga *missing value* tersembunyi, yaitu placeholder yang diisi sebagai teks. Batang merah adalah NaN asli, batang gelap adalah placeholder. Gabungan keduanya menunjukkan kondisi kosong yang sebenarnya.

# In[10]:


def placeholder_pct(s):
    return s.astype(str).str.strip().str.lower().isin({"?", "-", "tidak diisi"}).mean() * 100

hidden = pd.DataFrame({
    "NaN_%": df_raw.isna().mean() * 100,
    "placeholder_%": df_raw.apply(placeholder_pct),
})
hidden["total_kosong_%"] = hidden.sum(axis=1)
hidden = hidden.sort_values("total_kosong_%", ascending=False)
display(hidden.round(2))

fig, ax = plt.subplots(figsize=(11, 4.5))
hidden[["NaN_%", "placeholder_%"]].plot(kind="bar", stacked=True, ax=ax, color=["#e07a5f", "#3d405b"])
ax.set_title("Missing value sebenarnya: NaN + placeholder ('?', '-', 'tidak diisi')")
ax.set_ylabel("% baris")
plt.xticks(rotation=75, ha="right"); plt.tight_layout(); plt.show()


# ### 1.3 Identifikasi masalah kualitas data

# **a. Duplikasi**

# Duplikat diperiksa dengan tiga cara:
# 1. **Semua kolom identik**: duplikat persis.
# 2. **`order_id` berulang**: satu pesanan tercatat dua kali dengan ID yang sama.
# 3. **Semua kolom identik kecuali `order_id`**: pesanan yang sama tercatat ulang dengan ID baru. Cara ketiga penting karena `order_id` selalu unik sehingga bisa menyembunyikan duplikat.
# 
# Terakhir dicek apakah ada duplikat yang targetnya berbeda. Jika ada, data tersebut saling bertentangan dan perlu keputusan khusus.

# In[11]:


dup_full = df_raw.duplicated().sum()
dup_no_id = df_raw.drop(columns="order_id").duplicated().sum()
dup_id = df_raw["order_id"].duplicated().sum()
print(f"Baris duplikat persis (semua kolom)        : {dup_full}")
print(f"order_id yang berulang                     : {dup_id}")
print(f"Duplikat jika order_id diabaikan            : {dup_no_id} ({dup_no_id/len(df_raw):.1%})")

# Apakah ada duplikat dengan target berbeda?
x_cols = [c for c in df_raw.columns if c not in ("order_id", TARGET)]
grp = df_raw[df_raw.duplicated(subset=x_cols, keep=False)].groupby(x_cols, dropna=False)[TARGET].nunique()
print(f"Kelompok duplikat dengan target berbeda    : {(grp > 1).sum()}")


# Tidak ada baris yang identik persis karena setiap baris punya `order_id` berbeda. Namun, **5.842 baris (23%) identik di semua kolom selain `order_id`**, termasuk targetnya. Ini adalah pesanan yang tercatat ganda dengan ID baru. Jika dibiarkan, salinan yang sama bisa masuk ke data latih dan data uji sekaligus, sehingga skor evaluasi terlihat lebih bagus dari kenyataan.

# **b. Konsistensi penulisan kategori**

# Kolom kategori seharusnya hanya berisi sedikit nilai baku. Tabel di bawah membandingkan jumlah nilai unik **sebelum** dan **sesudah** penulisan dirapikan (huruf diseragamkan dan spasi dihapus). Selisih yang besar berarti banyak variasi penulisan untuk kategori yang sama. Jika tidak dirapikan, model akan menganggap `High` dan `high` sebagai dua kategori berbeda.

# In[12]:


cat_check = ["customer_segment", "order_priority", "delivery_status", "package_size", "product_category",
             "payment_method", "shipping_method", "preferred_contact_channel", "customer_city"]
clean_preview = clean_dataframe(df_raw, drop_cols=False)
consistency = pd.DataFrame({
    "nilai_unik_mentah": [df_raw[c].nunique() for c in cat_check],
    "nilai_unik_setelah_dirapikan": [clean_preview[c].nunique() for c in cat_check],
}, index=cat_check)
display(consistency)
print("Contoh variasi penulisan pada order_priority:")
print(df_raw["order_priority"].value_counts().to_dict())


# Satu kategori ditulis dengan banyak cara: huruf besar/kecil (`NORMAL`, `normal`), spasi di awal/akhir (`" High"`, `"Edmonton "`). Misalnya `order_priority` punya 23 nilai unik padahal kategori aslinya hanya 4 (*Low, Normal, High, Urgent*).

# **c. Nilai tidak wajar (placeholder dan di luar rentang logis)**

# Nilai tidak wajar dicek berdasarkan **rentang logis** setiap kolom: rating hanya boleh 1-5, lama proses gudang tidak mungkin negatif, dan seterusnya. Boxplot di kiri memperlihatkan nilai ekstrem `warehouse_processing_hours`, histogram di kanan memperlihatkan sebaran nilai yang wajar.

# In[13]:


rating_raw = df_raw["customer_rating"].value_counts().sort_index()
print("customer_rating (skala seharusnya 1-5):"); print(rating_raw.to_dict())

wph = df_raw["warehouse_processing_hours"]
print(f"\nwarehouse_processing_hours < 0 jam       : {(wph < 0).sum()} baris (min {wph.min()})")
print(f"warehouse_processing_hours > 168 jam     : {(wph > 168).sum()} baris (max {wph.max()})")
print(f"Rentang wajar (persentil 1-99, tanpa ekstrem): {wph[(wph>=0)&(wph<=168)].quantile([.01,.99]).round(1).tolist()}")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
sns.boxplot(x=wph, ax=axes[0], color="#81b29a"); axes[0].set_title("warehouse_processing_hours (mentah)")
sns.histplot(wph[(wph >= 0) & (wph <= 168)], bins=40, ax=axes[1], color="#81b29a")
axes[1].set_title("warehouse_processing_hours (0-168 jam)")
plt.tight_layout(); plt.show()


# - `customer_rating` berisi **150, 200, dan 999** (±300 baris), padahal skalanya 1-5. Nilai ini adalah kode isian, bukan rating.
# - `warehouse_processing_hours` berisi **383 nilai negatif** dan **388 nilai di atas 1.000 jam** (lebih dari 41 hari). Data wajar berada di kisaran 0-48 jam, jadi nilai ekstrem ini dianggap salah input.
# - `product_weight_kg` bernilai 0,1 kg pada 4.321 baris, terutama paket *Small*. Nilai ini masih masuk akal sebagai batas berat minimum, sehingga dipertahankan.

# **d. Format data yang tidak sesuai**

# Format data dicek dengan melihat contoh nilai kolom yang tipenya tidak sesuai harapan.

# In[14]:


print("order_value_band:", df_raw["order_value_band"].value_counts().to_dict())
print("\naccount_age_months (contoh):", df_raw["account_age_months"].value_counts().head(25).index.tolist())
print("\norigin_zone_code (contoh):", df_raw["origin_zone_code"].dropna().head(8).tolist())
print("\norder_date (contoh):", df_raw["order_date"].head(5).tolist(), "| tipe:", df_raw["order_date"].dtype)


# - `order_value_band` berisi **`Oct-49`** pada 8.714 baris. Ini adalah rentang **`10-49`** yang otomatis diubah Excel menjadi tanggal (Oktober-49).
# - `account_age_months` mencampur format angka (`5`), teks (`5 months`), dan batas terbuka (`<1`, `>20`).
# - Kolom angka (berat, hari pengiriman, rating, percobaan kirim) tersimpan sebagai teks karena tercampur placeholder.
# - `origin_zone_code` memakai pemisah yang tidak konsisten (`CSV-IL-699` vs `OPS_ON_498`) dan memiliki lebih dari 10 ribu nilai unik.
# - `order_date` tersimpan sebagai teks, bukan tipe tanggal.

# **e. Potensi data leakage**

# **Data leakage** terjadi ketika model dilatih dengan informasi yang **tidak akan tersedia saat prediksi dilakukan**, biasanya karena informasi itu baru muncul setelah target terjadi. Model seperti ini mendapat skor sangat tinggi saat diuji, tetapi gagal di dunia nyata.
# 
# Tabel silang di bawah membandingkan apakah `return_reason` terisi dengan nilai target.

# In[15]:


leak = pd.crosstab(df_raw["return_reason"].notna().map({True: "return_reason terisi", False: "return_reason kosong"}),
                   df_raw[TARGET], margins=True)
display(leak)
print("Tingkat retur bila return_reason terisi :", round(df_raw.loc[df_raw.return_reason.notna(), TARGET].mean(), 3))
print("Tingkat retur bila return_reason kosong :", round(df_raw.loc[df_raw.return_reason.isna(), TARGET].mean(), 3))


# `return_reason` (alasan retur) terisi pada 87% pesanan yang diretur dan hanya 4% pesanan yang tidak diretur. Secara bisnis, alasan retur **baru diketahui setelah pelanggan mengajukan retur**, jadi kolom ini tidak tersedia saat prediksi dibutuhkan. Memakainya sebagai fitur sama dengan "mengintip jawaban". Kolom ini adalah **sumber data leakage** dan harus dibuang.

# **f. Kolom dengan informasi minim**

# Beberapa kolom diperiksa apakah membawa informasi yang berguna:
# - **`customer_city`** diuji dengan **chi-square** (apakah tingkat retur berbeda antarkota) dan **Cramér's V** (seberapa kuat hubungannya, skala 0-1; di bawah 0,1 dianggap sangat lemah). Dengan ~100 kategori, p-value mudah kecil meskipun hubungannya lemah, jadi kekuatan hubungan (Cramér's V) lebih penting untuk dilihat.
# - **`product_certification`** dan **`origin_zone_code`** dicek persentase kosong dan jumlah nilai uniknya.
# - **`order_date`** dicek apakah ada pola musiman (tingkat retur per bulan).

# In[16]:


city_clean = clean_preview["customer_city"]
ct = pd.crosstab(city_clean, df_raw[TARGET])
chi2, p_city, _, _ = chi2_contingency(ct)
cramers_v = np.sqrt(chi2 / ct.values.sum())
print(f"customer_city: {city_clean.nunique()} kota, chi-square p-value = {p_city:.3f}, Cramer's V = {cramers_v:.3f}")
print(f"Tingkat retur per kota: rata-rata {df_raw.groupby(city_clean)[TARGET].mean().mean():.3f}, sebagian besar kota di rentang "
      f"{df_raw.groupby(city_clean)[TARGET].mean().quantile(.1):.2f}-{df_raw.groupby(city_clean)[TARGET].mean().quantile(.9):.2f}")
print(f"product_certification kosong: {df_raw.product_certification.isna().mean():.1%}")
print(f"origin_zone_code kosong     : {df_raw.origin_zone_code.isna().mean():.1%}, nilai unik: {df_raw.origin_zone_code.nunique()}")
month = pd.to_datetime(df_raw["order_date"], format="%m/%d/%Y").dt.month
print("Tingkat retur per bulan order_date:", df_raw.groupby(month)[TARGET].mean().round(3).to_dict())


# **Ringkasan temuan kualitas data**

# In[17]:


findings = pd.DataFrame([
    ["Duplikasi", "23% baris identik kecuali order_id", f"{dup_no_id} baris", "Hapus duplikat"],
    ["Missing value (NaN)", "return_reason, product_certification, origin_zone_code, survey_satisfaction_score, order_amount_hike_pct, locker_distance_km",
     "0,2% – 95%", "Imputasi median/modus di Pipeline, atau buang kolom"],
    ["Placeholder", "'?', '-', 'tidak diisi' di kolom kategorikal & angka-teks", "±1-3% per kolom", "Ubah menjadi NaN"],
    ["Inkonsistensi kategori", "Huruf besar/kecil dan spasi berlebih", "mis. order_priority 23 → 4 nilai", "Seragamkan ke label baku"],
    ["Di luar rentang", "customer_rating 150/200/999; warehouse_processing_hours < 0 atau > 1.000", f"{(pd.to_numeric(df_raw.customer_rating, errors='coerce') > 5).sum()} + {((wph < 0) | (wph > 168)).sum()} baris", "Ubah menjadi NaN, lalu imputasi"],
    ["Format salah", "Oct-49, '5 months', '<1', '>20', angka tersimpan sebagai teks", "8.714 baris Oct-49", "Parsing ke angka/ordinal"],
    ["Data leakage", "return_reason hanya ada setelah retur", "6.310 baris terisi", "Buang kolom"],
    ["Fitur tidak relevan", "order_id, order_date, origin_zone_code, product_certification, customer_city", "-", "Buang kolom"],
    ["Fitur redundan", "account_age_months vs estimated_monthly_spend_usd", "r = 0,98", "Dicatat; tetap dipakai"],
], columns=["Masalah", "Kolom / contoh", "Jumlah", "Penanganan di skenario Preprocessing"])
display(findings)


# ### 1.4 Distribusi target

# Distribusi target menunjukkan apakah kelas seimbang. Ini menentukan metrik evaluasi yang tepat dan apakah perlu penanganan *imbalance*.

# In[18]:


counts = df_raw[TARGET].value_counts().sort_index()
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(x=TARGET, data=df_raw, ax=axes[0], hue=TARGET, palette=["#81b29a", "#e07a5f"], legend=False)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 200, f"{v:,} ({v/len(df_raw):.0%})", ha="center")
axes[0].set_title("Jumlah pesanan per kelas"); axes[0].set_xticks([0, 1], ["0 = Tidak retur", "1 = Retur"])
axes[1].pie(counts, labels=["Tidak retur", "Retur"], autopct="%1.0f%%", colors=["#81b29a", "#e07a5f"], startangle=90)
axes[1].set_title("Proporsi kelas")
plt.tight_layout(); plt.show()
print(f"Rasio kelas mayoritas : minoritas = {counts[0]/counts[1]:.1f} : 1")


# Target **tidak seimbang**: 75% pesanan tidak diretur dan 25% diretur (rasio 3:1). Akibatnya:
# - **Accuracy menyesatkan**: model yang selalu menebak "tidak retur" sudah mendapat accuracy 75%.
# - Metrik utama yang dipakai adalah **F1-score kelas retur (1)** karena menyeimbangkan precision (berapa banyak prediksi retur yang benar) dan recall (berapa banyak retur yang berhasil ditangkap).
# - Penanganan imbalance (SMOTE) diterapkan pada skenario preprocessing, **hanya pada data latih**.

# ### 1.5 Analisis korelasi fitur numerik

# **Korelasi Pearson (r)** mengukur kekuatan hubungan linear antara dua variabel numerik, dengan nilai -1 sampai +1:
# - mendekati **+1**: jika satu naik, yang lain ikut naik;
# - mendekati **-1**: jika satu naik, yang lain turun;
# - mendekati **0**: tidak ada hubungan linear.
# 
# Heatmap (a) memakai 7 kolom yang memang bertipe numerik di dataset. Heatmap (b) memakai semua kolom angka setelah kolom angka-teks dikonversi, sehingga gambarannya lebih lengkap. Warna merah berarti korelasi positif, biru berarti negatif. Baris/kolom `return_requested` menunjukkan hubungan setiap fitur dengan target.

# In[19]:


fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
raw_num = df_raw.select_dtypes(include="number")
sns.heatmap(raw_num.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0], cbar=False)
axes[0].set_title("(a) Kolom numerik bawaan dataset")

num_conv = clean_preview[NUMERIC_FEATURES + [TARGET]]
sns.heatmap(num_conv.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1], annot_kws={"size": 8})
axes[1].set_title("(b) Setelah kolom angka-teks dikonversi ke numerik")
plt.tight_layout(); plt.show()

corr_target = num_conv.corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False)
display(corr_target.round(3).to_frame("korelasi_dengan_target"))


# Korelasi hanya menangkap hubungan linear. Untuk melihat pola yang lebih jelas, grafik berikut menampilkan **tingkat retur (proporsi retur) per kelompok nilai** dari fitur-fitur yang korelasinya paling kuat. Garis putus-putus abu-abu adalah rata-rata tingkat retur seluruh data (25%). Batang di atas garis berarti kelompok tersebut lebih sering retur daripada rata-rata.

# In[20]:


fig, axes = plt.subplots(2, 3, figsize=(16, 8))
plot_df = clean_preview.copy()
plot_df["survey_bin"] = pd.cut(plot_df["survey_satisfaction_score"], [0, 2, 4, 6, 8, 10])
plot_df["hike_bin"] = pd.cut(plot_df["order_amount_hike_pct"], [10, 13, 16, 19, 22, 30])
specs = [("support_contact_count", "Kontak ke layanan dukungan"), ("survey_bin", "Skor survei kepuasan"),
         ("hike_bin", "Kenaikan nilai pesanan (%)"), ("customer_rating", "Rating pelanggan"),
         ("account_age_months", "Usia akun (bulan)"), ("promised_delivery_days", "Janji lama kirim (hari)")]
for ax, (col, title) in zip(axes.ravel(), specs):
    rate = plot_df.groupby(col, observed=True)[TARGET].mean()
    rate.plot(kind="bar", ax=ax, color="#e07a5f")
    ax.axhline(df_raw[TARGET].mean(), ls="--", color="gray", lw=1)
    ax.set_title(f"Tingkat retur vs {title}"); ax.set_ylabel("tingkat retur"); ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0 if col != "account_age_months" else 90)
plt.tight_layout(); plt.show()


# **Insight utama EDA**
# - `support_contact_count` paling kuat berhubungan dengan retur (r ≈ +0,53). Tanpa kontak ke layanan dukungan tingkat retur hanya ±6%, pada 3 kontak naik ke ±56%, dan pada 5 kontak atau lebih di atas 88%.
# - `survey_satisfaction_score` (r ≈ -0,36) dan `customer_rating` (r ≈ -0,20) berhubungan negatif: pelanggan yang kurang puas lebih sering retur. Rating 4-5 memiliki tingkat retur sekitar 15%, rating 1-3 sekitar 30-37%.
# - `order_amount_hike_pct` (r ≈ -0,33): kenaikan nilai pesanan yang kecil berkaitan dengan retur lebih tinggi.
# - Akun baru (usia di bawah 2 bulan) memiliki tingkat retur sekitar 41-44%, jauh di atas rata-rata 25%.
# - **Multikolinearitas:** `account_age_months` dan `estimated_monthly_spend_usd` berkorelasi sangat tinggi (r ≈ 0,98), artinya keduanya membawa informasi yang hampir sama. Pasangan fitur lain berkorelasi lemah (|r| < 0,2). Keduanya tetap dipakai karena Random Forest tidak terganggu oleh fitur yang redundan, tetapi koefisien Logistic Regression untuk kedua fitur ini perlu dibaca bersama.
# - `locker_distance_km`, `estimated_monthly_spend_usd`, dan `warehouse_processing_hours` nyaris tidak berkorelasi dengan target.

# # 2. Direct Modeling

# Skenario ini menjadi **baseline**: semua kolom selain target dipakai sebagai fitur (termasuk `order_id`, `order_date`, dan `return_reason`), tanpa pembersihan. Konversi yang dilakukan hanya yang minimal agar model bisa berjalan:
# - kolom numerik: isi NaN dengan median;
# - kolom teks: isi NaN dengan `"missing"` lalu ubah ke angka dengan `OrdinalEncoder`.
# 
# Konversi minimal ini tetap dibungkus `Pipeline` sehingga statistiknya hanya dipelajari dari data latih.

# ### Metrik evaluasi yang dipakai
# 
# Semua model dievaluasi dengan metrik yang sama. Dalam konteks ini, kelas **positif** adalah **retur (1)**.
# 
# | Istilah | Arti dalam kasus ini |
# |---|---|
# | **True Positive (TP)** | Pesanan retur yang berhasil diprediksi retur |
# | **False Positive (FP)** | Pesanan tidak retur yang keliru diprediksi retur (alarm palsu) |
# | **False Negative (FN)** | Pesanan retur yang lolos, diprediksi tidak retur |
# | **True Negative (TN)** | Pesanan tidak retur yang diprediksi tidak retur |
# 
# | Metrik | Rumus | Pertanyaan yang dijawab |
# |---|---|---|
# | **Accuracy** | (TP + TN) / semua | Berapa persen tebakan yang benar secara keseluruhan? |
# | **Precision** | TP / (TP + FP) | Dari semua pesanan yang diprediksi retur, berapa yang benar-benar retur? |
# | **Recall** | TP / (TP + FN) | Dari semua pesanan yang benar-benar retur, berapa yang berhasil dikenali? |
# | **F1-score** | 2 × P × R / (P + R) | Rata-rata harmonik precision dan recall; tinggi hanya jika keduanya tinggi |
# 
# **Confusion matrix** menampilkan keempat angka TP, FP, FN, TN dalam tabel 2×2: baris adalah kelas aktual, kolom adalah kelas prediksi. Diagonal (kiri atas dan kanan bawah) adalah prediksi yang benar.
# 
# Sel di bawah mendefinisikan fungsi bantu agar evaluasi ke-9 model konsisten: `evaluate()` menghitung metrik dan mencetak *classification report*, `plot_confusion()` menggambar confusion matrix, dan `make_models()` membuat ketiga model dengan parameter default.

# In[21]:


results = []          # menampung metrik 9 model
fitted_models = {}    # menampung model terlatih

def evaluate(model, X_test, y_test, model_name, scenario, extra=None):
    y_pred = model.predict(X_test)
    row = {
        "Skenario": scenario, "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
    }
    if extra: row.update(extra)
    results.append(row)
    fitted_models[(scenario, model_name)] = model
    print(f"=== {scenario} | {model_name} ===")
    print(classification_report(y_test, y_pred, target_names=["Tidak retur (0)", "Retur (1)"], digits=4))
    return y_pred

def plot_confusion(preds, y_test, scenario):
    fig, axes = plt.subplots(1, len(preds), figsize=(5 * len(preds), 4.2))
    for ax, (name, y_pred) in zip(axes, preds.items()):
        ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=["Tidak retur", "Retur"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d")
        ax.set_title(f"{name}\nF1 = {f1_score(y_test, y_pred):.4f}")
    fig.suptitle(f"Confusion matrix - {scenario}", fontsize=13, y=1.02)
    plt.tight_layout(); plt.show()

def make_models():
    # Parameter default; max_iter dinaikkan hanya agar Logistic Regression konvergen (bukan tuning).
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        "Voting (LR+KNN+DT)": VotingClassifier(
            estimators=[("lr", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                        ("knn", KNeighborsClassifier()),
                        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE))],
            voting="soft"),
    }


# **Train-test split** memisahkan data menjadi data latih (80%) untuk melatih model dan data uji (20%) untuk menilai model pada data yang belum pernah dilihatnya.
# - **`stratify=y`** menjaga proporsi kelas (75:25) sama di data latih dan data uji. Tanpa ini, data uji bisa kebetulan berisi terlalu banyak atau terlalu sedikit retur.
# - **`random_state=42`** membuat pembagian selalu sama setiap kali notebook dijalankan.
# 
# Konversi minimal juga disiapkan di sini: imputasi median untuk kolom angka dan `OrdinalEncoder` (mengubah setiap kategori teks menjadi angka urut) untuk kolom teks. Keduanya dibungkus `ColumnTransformer` agar hanya dipelajari dari data latih.

# In[22]:


# 2.1 Target (y) dan fitur (X): seluruh kolom selain target
X_direct = df_raw.drop(columns=[TARGET])
y_direct = df_raw[TARGET]

# 2.2 Train-test split berstrata dengan random_state tetap
X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
    X_direct, y_direct, test_size=TEST_SIZE, stratify=y_direct, random_state=RANDOM_STATE)
print("Train:", X_train_d.shape, "| Test:", X_test_d.shape)
print("Proporsi retur train/test:", round(y_train_d.mean(), 3), "/", round(y_test_d.mean(), 3))

num_cols_d = X_direct.select_dtypes(include="number").columns.tolist()
cat_cols_d = [c for c in X_direct.columns if c not in num_cols_d]
minimal_conversion = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols_d),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols_d),
])
print(f"{len(num_cols_d)} kolom numerik, {len(cat_cols_d)} kolom teks di-encode ordinal")


# Ketiga model dilatih dengan parameter default lalu dievaluasi pada data uji. Untuk setiap model, *classification report* menampilkan precision, recall, dan F1 per kelas.

# In[23]:


# 2.3-2.5 Latih 3 model tanpa preprocessing lanjutan dan tanpa tuning, lalu evaluasi
preds_direct = {}
for name, model in make_models().items():
    pipe = Pipeline([("convert", clone(minimal_conversion)), ("model", model)])
    t0 = time.time(); pipe.fit(X_train_d, y_train_d)
    preds_direct[name] = evaluate(pipe, X_test_d, y_test_d, name, "1. Direct", {"Waktu latih (s)": time.time() - t0})
plot_confusion(preds_direct, y_test_d, "Direct Modeling")


# In[24]:


print(pd.DataFrame(results).round(4))


# **Catatan:** skor Direct Modeling terlihat sangat tinggi, terutama Random Forest. Ini **bukan** tanda model yang baik, melainkan efek dua masalah yang ditemukan di EDA:
# 1. `return_reason` ikut menjadi fitur. Model "mengintip jawaban" karena alasan retur hanya terisi jika pesanan sudah diretur.
# 2. 23% baris adalah duplikat, sehingga sebagian data uji punya salinan persis di data latih.
# 
# Kedua hal ini membuat skor Direct terlalu optimis dan tidak akan tercapai saat model dipakai untuk pesanan baru.

# In[25]:


# Bukti: tanpa return_reason, skor Random Forest direct langsung turun
rf_no_leak = Pipeline([("convert", ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols_d),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]),
         [c for c in cat_cols_d if c != "return_reason"])])),
    ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
rf_no_leak.fit(X_train_d, y_train_d)
print("F1 Random Forest direct DENGAN return_reason :", round(f1_score(y_test_d, fitted_models[("1. Direct", "Random Forest")].predict(X_test_d)), 4))
print("F1 Random Forest direct TANPA return_reason  :", round(f1_score(y_test_d, rf_no_leak.predict(X_test_d)), 4))


# # 3. Modeling dengan Preprocessing

# Preprocessing dibagi menjadi dua jenis agar tidak terjadi kebocoran data:
# 
# | Jenis | Langkah | Kapan dilakukan |
# |---|---|---|
# | **Berbasis aturan (stateless)** | placeholder → NaN, penyeragaman kategori, parsing angka-teks, nilai di luar rentang → NaN, buang kolom leakage/tidak relevan | Boleh pada seluruh data karena tidak mempelajari statistik apa pun. Tetap disertakan di Pipeline (`DataCleaner`) agar input baru di aplikasi diproses sama persis. |
# | **Penghapusan duplikat** | Hapus baris yang identik kecuali `order_id` | Sebelum split, agar salinan yang sama tidak masuk ke train dan test sekaligus. |
# | **Belajar dari data (stateful)** | imputasi median/modus, pemotongan outlier IQR, scaling, One-Hot Encoding, SMOTE | **Hanya di-fit pada data latih** melalui `Pipeline`. Dalam cross-validation, langkah ini di-fit ulang per fold. |

# ### 3.1 Pembersihan berbasis aturan dan penghapusan duplikat

# Sel berikut menjalankan pembersihan berbasis aturan pada seluruh data dan menampilkan contoh hasilnya. Langkah ini aman dilakukan sebelum split karena setiap baris diproses sendiri-sendiri tanpa melihat baris lain (tidak ada rata-rata, median, atau statistik lain yang dihitung).

# In[26]:


df_clean = clean_dataframe(df_raw, drop_cols=False)

# Penyeragaman kategori
for c in ["order_priority", "payment_method", "package_size"]:
    print(f"{c:15s}: {df_raw[c].nunique():>2} nilai mentah -> {sorted(df_clean[c].dropna().unique())}")

# Konversi format
print("\norder_value_band (ordinal 0-4):", df_clean["order_value_band"].value_counts().sort_index().to_dict())
print("account_age_months (angka)    :", sorted(df_clean["account_age_months"].dropna().unique()))
print("customer_rating (1-5)         :", df_clean["customer_rating"].value_counts().sort_index().to_dict())


# Duplikat dihapus **setelah** penulisan dirapikan, supaya baris yang hanya berbeda huruf besar/kecil juga terdeteksi. Yang disimpan adalah data **mentah** dari baris unik, karena pembersihannya nanti dilakukan lagi oleh `DataCleaner` di dalam Pipeline. Dengan begitu Pipeline yang disimpan bisa langsung menerima data mentah dari aplikasi.
# 
# Duplikat dihapus sebelum split agar salinan pesanan yang sama tidak masuk ke data latih dan data uji sekaligus.

# In[27]:


# Hapus duplikat: dicek setelah penulisan diseragamkan, order_id diabaikan
dup_mask = df_clean.drop(columns="order_id").duplicated(keep="first")
df_model = df_raw.loc[~dup_mask].reset_index(drop=True)   # data mentah unik; dibersihkan oleh Pipeline
print(f"Duplikat dihapus : {dup_mask.sum()}")
print(f"Data tersisa     : {df_model.shape}, proporsi retur = {df_model[TARGET].mean():.3f}")


# ### 3.2 Fitur yang dibuang dan fitur yang dipakai

# In[28]:


print("Kolom dibuang:")
reasons = {
    "order_id": "ID unik, tidak punya makna prediktif",
    "return_reason": "DATA LEAKAGE: hanya ada setelah retur diajukan",
    "order_date": "Tidak ada pola musiman terhadap retur (tingkat retur per bulan 23-27%)",
    "origin_zone_code": f"Mirip ID: {df_raw.origin_zone_code.nunique()} nilai unik dan 40% kosong",
    "product_certification": "95% kosong",
    "customer_city": f"~100 kota, hubungan dengan target sangat lemah (Cramer's V = {cramers_v:.2f}); menambah ~100 kolom OHE dan memperlambat model tanpa menaikkan F1",
}
for c in DROP_COLS:
    print(f"  - {c:22s}: {reasons[c]}")
print(f"\nFitur numerik/ordinal ({len(NUMERIC_FEATURES)}):", NUMERIC_FEATURES)
print(f"Fitur kategorikal ({len(CATEGORICAL_FEATURES)}):", CATEGORICAL_FEATURES)


# ### 3.3 Menetapkan kembali X dan y, lalu split dengan proporsi dan random_state yang sama

# Sesuai instruksi, X dan y ditetapkan ulang dari data yang sudah bebas duplikat, lalu dibagi dengan **proporsi (80:20) dan `random_state` (42) yang sama** seperti skenario Direct.

# In[29]:


X = df_model.drop(columns=[TARGET])
y = df_model[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Proporsi retur train/test:", round(y_train.mean(), 3), "/", round(y_test.mean(), 3))


# ### 3.4 Pipeline preprocessing (anti data leakage)

# Seluruh langkah yang mempelajari statistik data disusun dalam satu **Pipeline**. Saat `pipeline.fit(X_train, y_train)` dipanggil, setiap langkah mempelajari parameternya **hanya dari data latih**. Saat `pipeline.predict(X_test)` dipanggil, data uji hanya diubah memakai parameter tersebut. Inilah yang mencegah *data leakage*.
# 
# | Langkah | Kolom | Fungsi | Alasan |
# |---|---|---|---|
# | `DataCleaner` | semua | Pembersihan berbasis aturan | Input mentah apa pun diproses dengan cara yang sama |
# | `SimpleImputer(median)` | numerik | Mengisi NaN dengan median data latih | Median tidak terpengaruh outlier, berbeda dengan mean |
# | `IQRClipper` | berat, jarak loker, lama di gudang | Memotong outlier ke batas IQR | Ketiga kolom ini punya ekor panjang; nilai ekstrem dipotong, bukan dibuang, agar baris tetap terpakai |
# | `StandardScaler` | numerik | Mengubah skala menjadi rata-rata 0 dan simpangan baku 1 | Logistic Regression dan KNN sensitif terhadap skala; tanpa scaling, fitur bernilai besar (misalnya belanja dalam USD) akan mendominasi |
# | `SimpleImputer(most_frequent)` | kategorikal | Mengisi NaN dengan kategori terbanyak | Cara paling sederhana untuk kategori yang kosong |
# | `OneHotEncoder` | kategorikal | Mengubah tiap kategori menjadi kolom 0/1 | Kategori ini tidak punya urutan, jadi OHE lebih tepat daripada Ordinal Encoding yang memberi kesan urutan |
# | `SMOTE` | semua (setelah encoding) | Menambah sampel sintetis kelas retur | Menyeimbangkan kelas hanya di data latih |
# | model | - | LR / RF / Voting | - |
# 
# `order_value_band` diubah menjadi angka ordinal 0-4 oleh `DataCleaner` karena rentang nilai pesanan memang punya urutan (10-49 < 50-99 < ... < 1000+).

# In[30]:


OTHER_NUMERIC = [c for c in NUMERIC_FEATURES if c not in CLIP_FEATURES]

def build_preprocessor():
    return ColumnTransformer([
        # Kolom kontinu dengan outlier: imputasi median -> potong outlier IQR -> standardisasi
        ("num_clip", Pipeline([("imputer", SimpleImputer(strategy="median")),
                               ("clipper", IQRClipper(k=1.5)),
                               ("scaler", StandardScaler())]), CLIP_FEATURES),
        # Kolom numerik/ordinal lain: imputasi median -> standardisasi
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), OTHER_NUMERIC),
        # Kolom kategorikal: imputasi modus -> One-Hot Encoding
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
    ])

def build_pipeline(model):
    # imblearn Pipeline: SMOTE hanya dijalankan saat fit (data latih), tidak saat predict (data uji)
    return ImbPipeline([
        ("cleaner", DataCleaner()),
        ("preprocess", build_preprocessor()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])

print(build_pipeline(LogisticRegression()))


# **Cara kerja SMOTE (Synthetic Minority Over-sampling Technique):** untuk setiap sampel kelas minoritas, SMOTE mencari beberapa tetangga terdekat dari kelas yang sama, lalu membuat sampel baru di antara keduanya (interpolasi). Hasilnya, kelas minoritas bertambah tanpa sekadar menggandakan baris yang sama. Grafik di bawah menunjukkan jumlah kelas sebelum dan sesudah SMOTE pada data latih.

# In[31]:


# Ilustrasi efek SMOTE: hanya pada data latih
prep_demo = ImbPipeline([("cleaner", DataCleaner()), ("preprocess", build_preprocessor())]).fit(X_train, y_train)
Xt_demo = prep_demo.transform(X_train)
_, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(Xt_demo, y_train)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
y_train.value_counts().sort_index().plot(kind="bar", ax=axes[0], color=["#81b29a", "#e07a5f"])
axes[0].set_title(f"Data latih sebelum SMOTE (n={len(y_train):,})")
pd.Series(y_res).value_counts().sort_index().plot(kind="bar", ax=axes[1], color=["#81b29a", "#e07a5f"])
axes[1].set_title(f"Data latih setelah SMOTE (n={len(y_res):,})")
for ax in axes: ax.set_xticklabels(["Tidak retur", "Retur"], rotation=0)
plt.tight_layout(); plt.show()
print("Jumlah fitur setelah encoding:", Xt_demo.shape[1], "| Data uji TIDAK di-resample:", y_test.value_counts().to_dict())


# **Mengapa SMOTE?** Kelas retur hanya 25%. SMOTE membuat sampel sintetis kelas minoritas sehingga model tidak condong menebak "tidak retur". SMOTE dipasang di dalam `imblearn.Pipeline`, sehingga hanya diterapkan saat `fit` pada data latih (atau fold latih saat cross-validation). Data uji tetap berdistribusi asli (75:25) agar evaluasi mencerminkan kondisi nyata.

# ### 3.5 Melatih 3 model (tanpa tuning) dan evaluasi

# Ketiga model dilatih ulang dengan Pipeline preprocessing, masih dengan parameter default (tanpa tuning), lalu dievaluasi pada data uji yang sudah bebas duplikat.

# In[32]:


preds_prep = {}
for name, model in make_models().items():
    pipe = build_pipeline(model)
    t0 = time.time(); pipe.fit(X_train, y_train)
    preds_prep[name] = evaluate(pipe, X_test, y_test, name, "2. Preprocessing", {"Waktu latih (s)": time.time() - t0})
plot_confusion(preds_prep, y_test, "Modeling dengan Preprocessing")


# In[33]:


print(pd.DataFrame(results).round(4))


# Skor turun dibanding Direct, dan itu wajar: fitur bocoran (`return_reason`) dan duplikat sudah dihapus, sehingga skor ini adalah **perkiraan yang jujur** untuk pesanan baru. Perhatikan juga bahwa **recall naik** pada model linear dan voting berkat SMOTE: lebih banyak pesanan retur yang berhasil ditangkap.

# # 4. Hyperparameter Tuning

# - Metode: **`RandomizedSearchCV`**, lebih efisien daripada GridSearch untuk ruang parameter yang besar.
# - Validasi: **`StratifiedKFold(n_splits=5, shuffle=True)`**, proporsi kelas tiap fold sama dengan data latih.
# - Metrik: **`scoring="f1"`**, sesuai kondisi kelas yang tidak seimbang.
# - Yang di-tuning adalah seluruh Pipeline (preprocessing + SMOTE + model), sehingga preprocessing di-fit ulang di setiap fold dan tidak ada kebocoran dari fold validasi.

# **Cara kerja tuning di notebook ini**
# 1. **Stratified K-Fold (K = 5):** data latih dibagi menjadi 5 bagian dengan proporsi kelas yang sama. Model dilatih pada 4 bagian dan divalidasi pada 1 bagian, diulang 5 kali secara bergantian. Skor akhirnya rata-rata dari 5 putaran, sehingga lebih stabil daripada satu kali validasi.
# 2. **RandomizedSearchCV:** mencoba sejumlah kombinasi hyperparameter yang diambil acak dari ruang pencarian (20 kombinasi untuk LR dan Voting, 15 untuk Random Forest karena lebih berat). GridSearchCV mencoba semua kombinasi, yang jumlahnya bisa ribuan; RandomizedSearch jauh lebih cepat dengan hasil yang biasanya mendekati.
# 3. **`scoring="f1"`:** kombinasi terbaik dipilih berdasarkan F1 kelas retur, bukan accuracy.
# 4. Data uji **tidak dipakai sama sekali** selama tuning.
# 
# **Hyperparameter yang dicari**
# 
# | Model | Hyperparameter | Arti |
# |---|---|---|
# | Logistic Regression | `C` | Kebalikan kekuatan regularisasi. C kecil = model lebih sederhana (mencegah overfit), C besar = model lebih mengikuti data latih |
# | | `class_weight` | `balanced` memberi bobot lebih besar pada kelas minoritas |
# | Random Forest | `n_estimators` | Jumlah pohon keputusan |
# | | `max_depth` | Kedalaman maksimum tiap pohon |
# | | `min_samples_split` | Jumlah sampel minimum agar sebuah node boleh dipecah |
# | | `min_samples_leaf` | Jumlah sampel minimum di setiap daun; nilai besar membuat pohon lebih umum |
# | | `max_features` | Banyaknya fitur yang dipertimbangkan setiap kali pohon membuat percabangan |
# | Voting | `lr__C` | Regularisasi komponen Logistic Regression |
# | | `knn__n_neighbors`, `knn__weights` | Jumlah tetangga KNN dan cara pembobotannya (sama rata atau berdasarkan jarak) |
# | | `dt__max_depth`, `dt__min_samples_leaf` | Pembatasan pohon pada komponen Decision Tree |
# | | `weights` | Bobot suara tiap model dalam voting (urutan LR, KNN, DT) |
# 
# Prefiks `model__` pada nama parameter menunjuk ke langkah bernama `model` di dalam Pipeline.

# In[34]:


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

search_spaces = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        {"model__C": loguniform(1e-3, 1e2),
         "model__class_weight": [None, "balanced"]},
        20),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {"model__n_estimators": randint(100, 400),
         "model__max_depth": [6, 8, 10, 14, 20, None],
         "model__min_samples_split": randint(2, 30),
         "model__min_samples_leaf": randint(1, 20),
         "model__max_features": ["sqrt", "log2", 0.3, 0.5]},
        15),
    "Voting (LR+KNN+DT)": (
        VotingClassifier(
            estimators=[("lr", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
                        ("knn", KNeighborsClassifier()),
                        ("dt", DecisionTreeClassifier(random_state=RANDOM_STATE))],
            voting="soft"),
        {"model__lr__C": loguniform(1e-3, 1e2),
         "model__knn__n_neighbors": randint(5, 61),
         "model__knn__weights": ["uniform", "distance"],
         "model__dt__max_depth": randint(3, 15),
         "model__dt__min_samples_leaf": randint(5, 80),
         "model__weights": [[1, 1, 1], [2, 1, 1], [1, 1, 2], [2, 1, 2], [3, 1, 2]]},
        20),
}

searches, best_params_all = {}, {}
for name, (model, space, n_iter) in search_spaces.items():
    t0 = time.time()
    search = RandomizedSearchCV(build_pipeline(model), space, n_iter=n_iter, scoring="f1", cv=cv,
                                n_jobs=-1, random_state=RANDOM_STATE, refit=True)
    search.fit(X_train, y_train)
    searches[name] = search
    best_params_all[name] = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v)
                             for k, v in search.best_params_.items()}
    print(f"{name}: CV F1 terbaik = {search.best_score_:.4f}  ({time.time() - t0:.0f} detik)")
    print("   best params:", best_params_all[name])


# Konfigurasi terbaik dari tuning dilatih ulang pada **seluruh data latih** (bukan hanya 4/5 bagian seperti saat cross-validation), lalu dievaluasi pada data uji.

# In[35]:


# Latih ulang best estimator pada seluruh data latih, lalu evaluasi di data uji
preds_tuned = {}
for name, search in searches.items():
    best_model = clone(search.best_estimator_)
    t0 = time.time(); best_model.fit(X_train, y_train)
    preds_tuned[name] = evaluate(best_model, X_test, y_test, name, "3. Tuning",
                                 {"Waktu latih (s)": time.time() - t0, "CV F1": search.best_score_})
plot_confusion(preds_tuned, y_test, "Setelah Hyperparameter Tuning")


# # 5. Perbandingan dan Analisis Model

# ### 5.1 Tabel perbandingan 9 model

# Tabel berikut merangkum metrik ke-9 model. Kolom **CV F1** hanya terisi untuk model hasil tuning (rata-rata F1 dari 5 fold cross-validation). Warna hijau yang lebih pekat menandakan F1-score lebih tinggi.

# In[36]:


res = pd.DataFrame(results)
cols = ["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-score", "CV F1", "Waktu latih (s)"]
res = res[cols]
print(res.round(4).to_string())


# Grafik batang membandingkan keempat metrik untuk setiap model dan skenario: abu-abu = Direct, hijau = Preprocessing, biru gelap = Tuning.

# In[37]:


fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
for ax, metric in zip(axes, ["Accuracy", "Precision", "Recall", "F1-score"]):
    sns.barplot(data=res, x="Model", y=metric, hue="Skenario", ax=ax, palette=["#bdbdbd", "#81b29a", "#3d405b"])
    ax.set_title(metric); ax.set_xlabel(""); ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=20)
    if metric != "F1-score": ax.get_legend().remove()
    for cont in ax.containers: ax.bar_label(cont, fmt="%.2f", fontsize=7)
plt.suptitle("Perbandingan 9 model (3 kategori × 3 skenario)", y=1.03, fontsize=14)
plt.tight_layout(); plt.show()


# Tabel selisih (Δ) menunjukkan besarnya perubahan F1 dari satu skenario ke skenario berikutnya untuk tiap model.

# In[38]:


pivot = res.pivot(index="Model", columns="Skenario", values="F1-score")
pivot["Δ Preprocessing vs Direct"] = pivot["2. Preprocessing"] - pivot["1. Direct"]
pivot["Δ Tuning vs Preprocessing"] = pivot["3. Tuning"] - pivot["2. Preprocessing"]
print("Perubahan F1-score antar skenario:")
display(pivot.round(4))

pivot_r = res.pivot(index="Model", columns="Skenario", values="Recall")
print("Recall per skenario:"); display(pivot_r.round(4))


# ### 5.2 Analisis pengaruh preprocessing dan tuning

# > Angka di bawah berasal dari run referensi (scikit-learn 1.10, imbalanced-learn 0.14). Jika Colab memakai versi library lain, angka bisa bergeser sedikit, tetapi polanya sama.
# 
# **Pengaruh preprocessing (Direct → Preprocessing)**
# - F1 ketiga model **turun**: Logistic Regression 0,812 → 0,695, Random Forest 0,924 → 0,690, Voting 0,767 → 0,656. Penurunan ini bukan karena preprocessing merusak model, melainkan karena skor Direct **tidak valid**:
#   1. Direct memakai `return_reason`. Saat kolom ini dibuang saja, F1 Random Forest Direct sudah turun dari 0,924 ke 0,801.
#   2. Sisa selisihnya berasal dari 5.842 duplikat. Di skenario Direct, banyak baris data uji punya salinan persis di data latih, sehingga model cukup "menghafal".
# - Skor skenario Preprocessing adalah perkiraan yang **jujur** untuk pesanan baru, karena fitur bocoran dan duplikat sudah dihapus serta semua statistik dipelajari hanya dari data latih.
# - Accuracy turun ke 0,81–0,86, tetapi tetap di atas baseline 0,75 (selalu menebak "tidak retur").
# - Berkat SMOTE, model linear menangkap lebih banyak retur: recall Logistic Regression 0,80 dan Voting 0,72. Random Forest default masih konservatif (recall 0,63) karena pohonnya tumbuh penuh dan cenderung menghafal sampel sintetis.
# 
# **Pengaruh hyperparameter tuning (Preprocessing → Tuning)**
# - **Voting** naik paling besar: F1 0,656 → 0,699 (+0,043). Komponen default-nya lemah (KNN dengan 5 tetangga dan Decision Tree tanpa batas kedalaman mudah overfit). Setelah tuning, KNN memakai 37 tetangga berbobot jarak, Decision Tree dibatasi (`max_depth` 14, `min_samples_leaf` 25), dan bobot suara [3, 1, 2] memberi peran lebih besar ke Logistic Regression dan Decision Tree.
# - **Random Forest** naik: F1 0,690 → 0,712 (+0,023). `min_samples_leaf` = 17 dan `min_samples_split` = 28 membuat pohon lebih umum, sehingga recall naik dari 0,63 ke 0,72 dan precision-recall menjadi seimbang.
# - **Logistic Regression** praktis tetap (0,695 → 0,694). Model linear dengan SMOTE sudah mendekati batas kemampuannya; tuning `C` dan `class_weight` hanya menggeser kekuatan regularisasi.
# - Kesimpulan: tuning paling berdampak pada model yang parameter default-nya mudah overfit (pohon dan KNN), dan kecil dampaknya pada model linear sederhana.

# ### 5.3 Penetapan model terbaik

# Model terbaik dipilih dari skenario Preprocessing dan Tuning saja, berdasarkan **F1-score tertinggi** pada data uji. Jika F1 sama, recall yang lebih tinggi diutamakan karena tujuan bisnisnya menangkap sebanyak mungkin calon retur.

# In[39]:


# Model Direct tidak ikut dipilih karena skornya bergantung pada fitur leakage (return_reason)
# dan duplikat yang bocor ke data uji. Pemilihan: F1-score data uji tertinggi pada skenario 2 & 3.
candidates = res[res["Skenario"] != "1. Direct"].sort_values(["F1-score", "Recall"], ascending=False)
display(candidates[["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-score", "CV F1"]].round(4))

best_row = candidates.iloc[0]
BEST_NAME, BEST_SCENARIO = best_row["Model"], best_row["Skenario"]
best_pipeline = fitted_models[(BEST_SCENARIO, BEST_NAME)]
print(f"\nMODEL TERBAIK: {BEST_NAME} ({BEST_SCENARIO})")
print(f"F1 = {best_row['F1-score']:.4f} | Recall = {best_row['Recall']:.4f} | Precision = {best_row['Precision']:.4f} | Accuracy = {best_row['Accuracy']:.4f}")


# **Model terbaik: Random Forest hasil tuning (skenario 3).** Alasannya:
# 1. **F1-score tertinggi** pada data uji (0,712) di antara model yang valid.
# 2. **Precision dan recall paling seimbang** (0,709 dan 0,715). Dari 958 pesanan retur di data uji, 685 berhasil dikenali, dan hanya 281 pesanan yang keliru ditandai retur. Logistic Regression memang punya recall lebih tinggi (0,80), tetapi precision-nya hanya 0,61, artinya hampir 4 dari 10 peringatan retur salah sasaran dan membuang biaya penanganan.
# 3. **Accuracy tertinggi** (0,855) di antara model non-Direct.
# 4. CV F1 ketiga model hasil tuning hampir sama (0,698–0,702, selisih kurang dari 0,005), sehingga performa pada data uji yang belum pernah dilihat menjadi pembeda. Random Forest juga tahan terhadap outlier, menangkap hubungan non-linear (misalnya lonjakan retur setelah 3 kontak ke layanan dukungan), dan menyediakan feature importance.
# 5. Model **Direct tidak dipilih** walaupun skornya paling tinggi, karena skor itu bergantung pada `return_reason` yang tidak tersedia saat prediksi dan pada duplikat yang bocor ke data uji.

# ### 5.4 Interpretasi model terbaik (feature importance)

# **Permutation importance** mengukur pentingnya sebuah fitur dengan cara mengacak nilai fitur itu di data uji, lalu melihat seberapa besar F1 turun. Jika F1 turun banyak, model sangat bergantung pada fitur tersebut. Jika F1 hampir tidak berubah, fitur itu tidak banyak berperan.
# 
# Kelebihan metode ini: dihitung pada fitur **asli** sebelum encoding (misalnya `product_category` sebagai satu fitur, bukan 12 kolom hasil OHE), dan bisa dipakai untuk model apa pun. Pengacakan diulang 10 kali; garis hitam di batang menunjukkan simpangan bakunya.

# In[40]:


# (a) Permutation importance pada data uji, dihitung untuk fitur ASLI (sebelum encoding).
#     Mengukur seberapa besar F1 turun jika nilai satu fitur diacak.
perm = permutation_importance(best_pipeline, X_test[FEATURES], y_test, scoring="f1",
                              n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
perm_imp = (pd.DataFrame({"fitur": FEATURES, "penurunan_F1": perm.importances_mean, "std": perm.importances_std})
            .sort_values("penurunan_F1", ascending=False).reset_index(drop=True))

fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(data=perm_imp, y="fitur", x="penurunan_F1", ax=ax, color="#e07a5f")
ax.errorbar(perm_imp["penurunan_F1"], range(len(perm_imp)), xerr=perm_imp["std"], fmt="none", c="black", lw=1)
ax.set_title(f"Permutation importance - {BEST_NAME}\n(penurunan F1 jika fitur diacak)")
plt.tight_layout(); plt.show()
display(perm_imp.round(4))


# Sebagai pembanding, grafik berikut menampilkan **importance bawaan model**. Untuk Random Forest, ini adalah *Gini importance*: seberapa besar sebuah fitur membantu memisahkan kelas di seluruh pohon. Nilainya dihitung per kolom hasil encoding, sehingga kategori tertentu (misalnya satu jenis pembayaran) tampil terpisah.

# In[41]:


# (b) Importance bawaan model pada fitur hasil encoding
model_step = best_pipeline.named_steps["model"]
feat_names = best_pipeline.named_steps["preprocess"].get_feature_names_out()
feat_names = [f.split("__", 1)[1] for f in feat_names]

if hasattr(model_step, "feature_importances_"):
    builtin = pd.Series(model_step.feature_importances_, index=feat_names); label = "Gini importance"
elif hasattr(model_step, "coef_"):
    builtin = pd.Series(model_step.coef_[0], index=feat_names); label = "Koefisien (positif = menaikkan peluang retur)"
else:  # VotingClassifier: pakai koefisien komponen Logistic Regression
    builtin = pd.Series(model_step.named_estimators_["lr"].coef_[0], index=feat_names); label = "Koefisien komponen LR"

top = builtin.reindex(builtin.abs().sort_values(ascending=False).index).head(15)
fig, ax = plt.subplots(figsize=(9, 5.5))
top[::-1].plot(kind="barh", ax=ax, color=["#e07a5f" if v > 0 else "#3d405b" for v in top[::-1]])
ax.set_title(f"15 fitur teratas - {label}"); plt.tight_layout(); plt.show()


# Importance hanya menunjukkan **seberapa penting** sebuah fitur, bukan **ke arah mana** pengaruhnya. Sel berikut menghitung tingkat retur per kelompok nilai untuk 5 fitur teratas, sehingga terlihat apakah nilai tinggi menaikkan atau menurunkan peluang retur.

# In[42]:


# Arah pengaruh fitur teratas: tingkat retur per kelompok nilai (data latih yang sudah dibersihkan)
train_view = DataCleaner().transform(X_train).assign(**{TARGET: y_train.values})
for col in perm_imp["fitur"].head(5):
    s = train_view[col]
    grp = pd.qcut(s, 4, duplicates="drop") if s.dtype.kind == "f" and s.nunique() > 8 else s
    print(f"\n{col}:")
    print(train_view.groupby(grp, observed=True)[TARGET].agg(tingkat_retur="mean", jumlah="size").round(3).to_string())


# **Faktor yang paling memengaruhi pengajuan retur** (permutation importance: seberapa besar F1 turun jika fitur diacak):
# 
# | Peringkat | Fitur | Penurunan F1 | Arah pengaruh |
# |---|---|---|---|
# | 1 | `support_contact_count` | ±0,30 | Semakin sering pelanggan menghubungi layanan dukungan, semakin besar peluang retur (0-1 kontak ±10%, 3 kontak ke atas ±68%). |
# | 2 | `order_amount_hike_pct` | ±0,10 | Kenaikan nilai pesanan yang kecil berkaitan dengan retur tinggi (11-13,7% → ±46%, di atas 18,8% → ±7%). |
# | 3 | `survey_satisfaction_score` | ±0,09 | Skor survei ≤ 5 → ±48% retur, skor di atas 7,8 → ±8%. |
# | 4 | `customer_rating` | ±0,03 | Rating 1-3 → 30-38% retur, rating 4-5 → 14-16%. |
# | 5+ | fitur lain | < 0,005 | Usia akun, nilai pesanan, kategori, dan faktor logistik (berat, jarak loker, lama di gudang, metode kirim) hampir tidak berpengaruh. |
# 
# **Makna bisnis**
# - Retur lebih banyak didorong oleh **pengalaman dan kepuasan pelanggan** daripada oleh proses pengiriman.
# - Jumlah kontak ke layanan dukungan adalah sinyal peringatan dini paling kuat. Perusahaan bisa membuat aturan eskalasi: pesanan yang pelanggannya sudah menghubungi layanan dukungan 2-3 kali ditangani khusus sebelum berujung retur.
# - Skor survei dan rating yang rendah dapat dipakai sebagai pemicu follow-up proaktif.
# 
# **Keterbatasan:** `support_contact_count`, `survey_satisfaction_score`, dan `customer_rating` kemungkinan tercatat setelah pesanan diterima. Model ini cocok dipakai setelah barang sampai di pelanggan, bukan saat checkout. Untuk prediksi saat checkout, model perlu dilatih ulang tanpa ketiga fitur tersebut.

# # 6. Menyimpan Model untuk Deployment

# Model terbaik disimpan **lengkap dengan seluruh Pipeline** (`DataCleaner` → imputasi → IQR clipping → scaling → One-Hot Encoding → model). Saat prediksi, langkah SMOTE otomatis dilewati oleh `imblearn.Pipeline`. Dengan begitu, aplikasi Streamlit cukup mengirim data mentah dan Pipeline akan memprosesnya dengan cara yang sama seperti saat training.
# 
# File yang dihasilkan:
# - `model/model_retur.joblib`: Pipeline model terbaik
# - `model/metadata.json`: metrik, parameter, feature importance, dan pilihan nilai input untuk form aplikasi
# - `requirements.txt`: versi library yang sama dengan lingkungan training (wajib sama agar model bisa dimuat di Streamlit Cloud)

# Model disimpan dengan **`joblib`** (format `.joblib`), cara yang direkomendasikan scikit-learn untuk menyimpan objek yang berisi array besar. `compress=3` memperkecil ukuran file.
# 
# `metadata.json` menyimpan informasi pendukung yang dibaca aplikasi: nama dan metrik model, confusion matrix, hasil perbandingan 9 model, feature importance, serta nilai minimum/maksimum/median setiap fitur dan daftar kategori untuk mengisi pilihan di form input.

# In[43]:


os.makedirs("model", exist_ok=True)
joblib.dump(best_pipeline, "model/model_retur.joblib", compress=3)

train_clean = DataCleaner().transform(X_train)
y_pred_best = best_pipeline.predict(X_test)
metadata = {
    "model_name": BEST_NAME,
    "scenario": BEST_SCENARIO,
    "best_params": best_params_all.get(BEST_NAME, {}) if BEST_SCENARIO == "3. Tuning" else {},
    "metrics": {k: float(best_row[k]) for k in ["Accuracy", "Precision", "Recall", "F1-score"]},
    "cv_f1": None if pd.isna(best_row["CV F1"]) else float(best_row["CV F1"]),
    "confusion_matrix": confusion_matrix(y_test, y_pred_best).tolist(),
    "threshold": 0.5,
    "comparison": [{k: (None if pd.isna(v) else (round(float(v), 4) if isinstance(v, (float, np.floating)) else v))
                    for k, v in r.items()} for r in res.drop(columns=["Waktu latih (s)"]).to_dict(orient="records")],
    "permutation_importance": perm_imp.round(5).to_dict(orient="records"),
    "numeric_stats": {c: {"min": float(train_clean[c].min()), "max": float(train_clean[c].max()),
                          "median": float(train_clean[c].median())} for c in NUMERIC_FEATURES},
    "categories": {c: sorted(train_clean[c].dropna().unique().tolist()) for c in CATEGORICAL_FEATURES},
    "category_mode": {c: train_clean[c].mode()[0] for c in CATEGORICAL_FEATURES},
    "base_return_rate": float(y.mean()),
    "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    "versions": {"python": __import__("platform").python_version(), "scikit-learn": sklearn.__version__,
                 "imbalanced-learn": imblearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
}
with open("model/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2, default=str)


# `requirements.txt` adalah daftar library yang dipasang Streamlit Cloud. Versi scikit-learn dan imbalanced-learn **harus sama** dengan yang dipakai saat training, karena model `.joblib` yang dibuat dengan satu versi belum tentu bisa dibaca versi lain.

# In[44]:


# requirements.txt untuk Streamlit Cloud: versi library disamakan dengan lingkungan training
import matplotlib
reqs = [
    "streamlit>=1.45",
    f"scikit-learn=={sklearn.__version__}",
    f"imbalanced-learn=={imblearn.__version__}",
    f"pandas=={pd.__version__}",
    f"numpy=={np.__version__}",
    f"joblib=={joblib.__version__}",
    "altair",
]
with open("requirements.txt", "w") as f:
    f.write("\n".join(reqs) + "\n")
print(open("requirements.txt").read())
print("Ukuran model:", round(os.path.getsize("model/model_retur.joblib") / 1e6, 2), "MB")


# Sebelum deployment, model diuji dengan cara yang sama seperti aplikasi memakainya: dimuat ulang dari file, lalu dipakai memprediksi 5 pesanan data uji dan satu input yang sengaja ditulis berantakan. Kolom `peluang_retur` adalah probabilitas retur dari model; pesanan diprediksi retur jika peluangnya ≥ 0,5.

# In[45]:


# Uji muat ulang model dan prediksi pada data mentah (seperti yang dilakukan aplikasi)
loaded = joblib.load("model/model_retur.joblib")
sample = X_test.sample(5, random_state=1)
out = sample[["order_priority", "customer_rating", "support_contact_count", "survey_satisfaction_score"]].copy()
out["peluang_retur"] = loaded.predict_proba(sample)[:, 1].round(3)
out["prediksi"] = loaded.predict(sample)
out["aktual"] = y_test.loc[sample.index].values
display(out)

# Input dengan format berantakan tetap bisa diproses karena DataCleaner ada di dalam Pipeline
messy = pd.DataFrame([{"customer_segment": " consumer", "order_priority": "LOW", "delivery_status": "delayed",
                       "package_size": "Small ", "product_category": "fashion", "account_age_months": "<1",
                       "order_value_band": "Oct-49", "payment_method": "paypal", "promised_delivery_days": "12",
                       "warehouse_processing_hours": 20.0, "shipping_method": "standard", "customer_rating": "2",
                       "delivery_attempts": "1", "survey_satisfaction_score": 3.1, "order_amount_hike_pct": 12.0,
                       "support_contact_count": 4, "locker_distance_km": 3.0, "product_weight_kg": "?",
                       "preferred_contact_channel": "Email", "estimated_monthly_spend_usd": 300.0}])
print("Peluang retur untuk input berantakan:", round(loaded.predict_proba(messy)[0, 1], 3))


# # 7. Kesimpulan

# Kesimpulan ini disusun mengikuti lima tujuan proyek, ditambah hasil deployment.
# 
# ---
# 
# #### 1. EDA dan kualitas data
# 
# Dataset berisi **25.000 pesanan** dengan target `return_requested` yang **tidak seimbang**: 75% pesanan tidak diretur dan 25% diretur (perbandingan 3:1). Karena itu, accuracy saja tidak cukup untuk menilai model. Model yang selalu menebak "tidak retur" sudah mendapat accuracy 75% tanpa benar-benar belajar, sehingga metrik utama yang dipakai adalah **F1-score kelas retur**.
# 
# Audit kualitas data menemukan enam masalah utama:
# 
# | Masalah | Penjelasan | Penanganan |
# |---|---|---|
# | **Duplikat** | 5.842 baris (23%) isinya sama persis di semua kolom, hanya berbeda di `order_id` (nomor ID pesanan). Artinya pesanan yang sama tercatat ulang dengan ID baru. | Dihapus sebelum data dibagi, agar salinan yang sama tidak masuk ke data latih dan data uji sekaligus. |
# | **Missing value tersembunyi** | Selain sel kosong (NaN), banyak kolom berisi **placeholder**, yaitu isian pengganti yang sebenarnya berarti data kosong: `?` (tanda tanya), `-` (tanda strip), dan teks `tidak diisi`. Placeholder ini tidak terdeteksi oleh `isna()` karena berupa teks. | Diubah menjadi NaN, lalu diisi dengan median (kolom angka) atau kategori terbanyak (kolom kategori). |
# | **Penulisan kategori tidak konsisten** | Satu kategori ditulis dengan banyak cara, misalnya `High`, `high`, `HIGH`, dan `" High"` (ada spasi di depan). Kolom `order_priority` (prioritas pesanan) punya 23 variasi tulisan padahal kategorinya hanya 4: Low, Normal, High, Urgent. | Diseragamkan ke satu label baku. |
# | **Nilai di luar rentang wajar** | `customer_rating` (rating pelanggan, skala 1-5) berisi angka 150, 200, dan 999. `warehouse_processing_hours` (lama pesanan diproses di gudang) berisi nilai negatif dan nilai di atas 1.000 jam, padahal umumnya 0-48 jam. | Diubah menjadi NaN, lalu diisi median. |
# | **Format data salah** | `order_value_band` (rentang nilai pesanan) berisi `Oct-49`, yaitu rentang **10-49** yang otomatis diubah Excel menjadi tanggal (Oktober-49). `account_age_months` (usia akun dalam bulan) mencampur angka `5`, teks `5 months`, `<1`, dan `>20`. | Dikembalikan ke format yang benar dan diubah menjadi angka. |
# | **Data leakage** | `return_reason` (alasan retur) baru terisi **setelah** pelanggan mengajukan retur. Jika dipakai sebagai fitur, model seolah "mengintip jawaban" dan skornya tampak sangat tinggi, padahal kolom ini tidak tersedia saat prediksi dibutuhkan. | Kolom dibuang. |
# 
# ---
# 
# #### 2. Tiga kategori model
# 
# Setiap kategori diwakili satu model, lalu masing-masing dilatih pada tiga skenario sehingga totalnya **9 model**:
# - **Konvensional: Logistic Regression**, model linear sederhana yang menjadi pembanding dasar.
# - **Ensemble Bagging: Random Forest**, kumpulan banyak pohon keputusan yang dilatih pada sampel data berbeda, lalu hasilnya digabung.
# - **Ensemble Voting: VotingClassifier**, gabungan Logistic Regression, KNN, dan Decision Tree. Ketiganya "memberi suara" berupa probabilitas, lalu prediksi akhir diambil dari rata-ratanya (*soft voting*).
# 
# ---
# 
# #### 3. Pengaruh setiap skenario
# 
# | Skenario | F1-score | Penjelasan |
# |---|---|---|
# | **Direct** (tanpa preprocessing) | 0,77-0,92 | Skornya paling tinggi tetapi **tidak bisa dipercaya**. Model memakai `return_reason` (data leakage), dan data uji masih berisi duplikat yang salinannya ada di data latih. Bukti: ketika `return_reason` dibuang saja, F1 Random Forest langsung turun dari 0,924 ke 0,801. |
# | **Preprocessing** | 0,66-0,69 | Skornya turun, tetapi inilah **perkiraan yang jujur** untuk pesanan baru. Leakage dan duplikat sudah dihapus, dan semua langkah yang mempelajari data (imputasi, scaling, encoding, SMOTE) dimasukkan ke dalam **Pipeline** sehingga hanya dipelajari dari data latih. **SMOTE** (teknik membuat sampel sintetis kelas minoritas) membantu model mengenali lebih banyak retur, misalnya recall Logistic Regression mencapai 0,80. |
# | **Tuning** | 0,69-0,71 | Pencarian hyperparameter dengan `RandomizedSearchCV` dan validasi silang `StratifiedKFold` 5 lipatan menaikkan F1 **Voting sebesar 0,043** dan **Random Forest sebesar 0,023**. Logistic Regression praktis tidak berubah karena model linear yang sederhana sudah mendekati batas kemampuannya. |
# 
# ---
# 
# #### 4. Model terbaik: Random Forest hasil tuning
# 
# | Metrik | Nilai | Arti |
# |---|---|---|
# | F1-score | 0,712 | Keseimbangan antara precision dan recall, tertinggi di antara model yang valid |
# | Precision | 0,709 | Dari semua pesanan yang diprediksi retur, 70,9% memang benar retur |
# | Recall | 0,715 | Dari semua pesanan yang benar-benar retur, 71,5% berhasil dikenali |
# | Accuracy | 0,855 | 85,5% dari seluruh prediksi benar |
# 
# Dari 958 pesanan retur di data uji, model mengenali **685** dan meleset **273**. Ada **281** pesanan tidak retur yang keliru ditandai retur (alarm palsu). Logistic Regression memang mengenali lebih banyak retur (recall 0,80), tetapi precision-nya hanya 0,61, artinya hampir 4 dari 10 peringatannya salah. Random Forest dipilih karena memberi keseimbangan terbaik antara menangkap retur dan menghindari alarm palsu.
# 
# ---
# 
# #### 5. Faktor yang paling memengaruhi retur
# 
# Pentingnya fitur diukur dengan **permutation importance**: nilai satu fitur diacak, lalu dilihat seberapa besar F1 turun. Semakin besar penurunannya, semakin penting fitur tersebut.
# 
# | Fitur | Arti fitur | Pola terhadap retur |
# |---|---|---|
# | `support_contact_count` | Jumlah kontak pelanggan ke layanan dukungan | Fitur terpenting. Pelanggan dengan 0-1 kontak hanya sekitar 10% yang retur, sedangkan dengan 3 kontak atau lebih sekitar 68% retur. |
# | `order_amount_hike_pct` | Persentase kenaikan nilai pesanan | Kenaikan kecil (11-13,7%) memiliki tingkat retur sekitar 46%, kenaikan di atas 18,8% hanya sekitar 7%. |
# | `survey_satisfaction_score` | Skor survei kepuasan (1-10) | Skor 5 ke bawah memiliki tingkat retur sekitar 48%, skor di atas 7,8 hanya sekitar 8%. |
# | `customer_rating` | Rating pelanggan terhadap pesanan (1-5) | Rating 1-3 memiliki tingkat retur 30-38%, rating 4-5 hanya 14-16%. |
# 
# Faktor logistik seperti berat produk, jarak ke loker, lama proses gudang, dan metode pengiriman hampir tidak berpengaruh. Artinya, retur lebih banyak dipicu oleh **pengalaman dan kepuasan pelanggan** daripada oleh proses pengiriman.
# 
# ---
# 
# #### 6. Deployment
# 
# Model terbaik disimpan **bersama seluruh Pipeline preprocessing**, sehingga aplikasi bisa menerima data mentah (termasuk tulisan yang berantakan seperti `HIGH` atau `?`) dan memprosesnya persis seperti saat training. File yang dihasilkan dan disimpan di repositori GitHub:
# 
# | File | Isi dan kegunaan |
# |---|---|
# | `model/model_retur.joblib` | File model Random Forest beserta seluruh langkah preprocessing. File inilah yang dimuat aplikasi untuk membuat prediksi. |
# | `model/metadata.json` | Informasi pendukung: metrik model, confusion matrix, hasil 9 model, feature importance, serta pilihan nilai untuk form input aplikasi. |
# | `retur_utils.py` | Fungsi pembersihan data yang dipakai bersama oleh notebook dan aplikasi. File ini wajib ada agar model bisa dimuat. |
# | `app.py` | Kode aplikasi Streamlit: form input, hasil prediksi, dan grafik penjelasan. |
# | `requirements.txt` | Daftar library beserta versinya yang dipasang Streamlit Cloud saat aplikasi dijalankan. |
