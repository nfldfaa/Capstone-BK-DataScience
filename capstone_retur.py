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
# **Disusun oleh:** Daffa Naufal Athallah
# 
# **Dataset:** `BK_DS_Ecommerce_Return.csv` (25.000 baris, 27 kolom) · **Target:** `return_requested` (1 = pesanan diajukan retur, 0 = tidak)
# 
# ### Latar belakang bisnis
# Retur menimbulkan biaya pengiriman balik, penanganan ulang barang, dan beban layanan pelanggan. Jika pesanan yang berpotensi diretur bisa dikenali lebih awal, perusahaan dapat memberi perhatian khusus (konfirmasi pesanan, pengecekan kualitas, follow-up layanan) sebelum retur terjadi.
# 
# ### Alur notebook
# 1. **EDA**: eksplorasi awal, missing value, audit kualitas data, distribusi target, korelasi.
# 2. **Direct Modeling**: 3 model dilatih langsung dengan konversi minimal.
# 3. **Modeling dengan Preprocessing**: pembersihan data, encoding, scaling, penghapusan fitur leakage, SMOTE, semuanya di dalam `Pipeline`.
# 4. **Hyperparameter Tuning**: `RandomizedSearchCV` + `StratifiedKFold`, metrik F1.
# 5. **Perbandingan 9 model** dan interpretasi (feature importance).
# 6. **Penyimpanan model** untuk deployment Streamlit.
# 
# **Tiga kategori model yang dipakai**
# | Kategori | Model | Alasan |
# |---|---|---|
# | Konvensional | Logistic Regression | Baseline linear yang cepat, stabil, dan mudah diinterpretasikan lewat koefisien. |
# | Ensemble Bagging | Random Forest | Menangkap hubungan non-linear dan interaksi antarfitur, tahan terhadap outlier, menyediakan feature importance. |
# | Ensemble Voting | VotingClassifier (Logistic Regression + KNN + Decision Tree, *soft voting*) | Menggabungkan tiga model konvensional dengan cara belajar yang berbeda (linear, berbasis jarak, berbasis aturan) sehingga kesalahan satu model bisa ditutup model lain. |
# 
# > Notebook ini dapat dijalankan dari atas ke bawah di Google Colab (**Runtime → Run all**). Dataset dibaca otomatis dari repositori GitHub.
# >
# > [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nfldfaa/Capstone-BK-DataScience/blob/main/Capstone_BK_DS_Prediksi_Retur.ipynb) · Repositori: [github.com/nfldfaa/Capstone-BK-DataScience](https://github.com/nfldfaa/Capstone-BK-DataScience)

# ## 0. Persiapan

# In[1]:


# Colab sudah menyediakan pandas, scikit-learn, matplotlib, dan seaborn.
# imbalanced-learn dipasang untuk SMOTE (oversampling di dalam Pipeline).


# File `retur_utils.py` berisi fungsi pembersihan data dan transformer kustom. File yang sama dipakai oleh aplikasi Streamlit, sehingga model yang disimpan dapat dimuat ulang di aplikasi.

# In[2]:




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


# In[4]:


DATA_URL = "https://raw.githubusercontent.com/nfldfaa/Capstone-BK-DataScience/main/data/BK_DS_Ecommerce_Return.csv"
LOCAL_PATHS = ["data/BK_DS_Ecommerce_Return.csv", "BK_DS_Ecommerce_Return.csv"]

path = next((p for p in LOCAL_PATHS if os.path.exists(p)), DATA_URL)
df_raw = pd.read_csv(path)
print("Sumber data :", path)
print("Ukuran data :", df_raw.shape)


# # 1. Exploratory Data Analysis (EDA)

# ### 1.1 Eksplorasi awal: 5 baris pertama, `info()`, dan `describe()`

# In[5]:


print(df_raw.head())


# In[6]:


df_raw.info()


# In[7]:


print(df_raw.describe().T)


# In[8]:


print(df_raw.describe(exclude="number").T)


# **Catatan awal:**
# - Hanya 7 kolom yang bertipe numerik. Kolom yang seharusnya angka, seperti `product_weight_kg`, `account_age_months`, `promised_delivery_days`, `customer_rating`, dan `delivery_attempts`, tersimpan sebagai teks (`object`). Ini tanda ada nilai non-angka di dalamnya.
# - `warehouse_processing_hours` memiliki nilai minimum negatif dan maksimum ribuan jam, jauh dari nilai tengahnya (sekitar 12 jam).
# - `order_id` unik untuk setiap baris, sehingga tidak membawa informasi prediktif.

# ### 1.2 Identifikasi missing value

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

# In[15]:


leak = pd.crosstab(df_raw["return_reason"].notna().map({True: "return_reason terisi", False: "return_reason kosong"}),
                   df_raw[TARGET], margins=True)
display(leak)
print("Tingkat retur bila return_reason terisi :", round(df_raw.loc[df_raw.return_reason.notna(), TARGET].mean(), 3))
print("Tingkat retur bila return_reason kosong :", round(df_raw.loc[df_raw.return_reason.isna(), TARGET].mean(), 3))


# `return_reason` (alasan retur) terisi pada 87% pesanan yang diretur dan hanya 4% pesanan yang tidak diretur. Secara bisnis, alasan retur **baru diketahui setelah pelanggan mengajukan retur**, jadi kolom ini tidak tersedia saat prediksi dibutuhkan. Memakainya sebagai fitur sama dengan "mengintip jawaban". Kolom ini adalah **sumber data leakage** dan harus dibuang.

# **f. Kolom dengan informasi minim**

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

# In[26]:


df_clean = clean_dataframe(df_raw, drop_cols=False)

# Penyeragaman kategori
for c in ["order_priority", "payment_method", "package_size"]:
    print(f"{c:15s}: {df_raw[c].nunique():>2} nilai mentah -> {sorted(df_clean[c].dropna().unique())}")

# Konversi format
print("\norder_value_band (ordinal 0-4):", df_clean["order_value_band"].value_counts().sort_index().to_dict())
print("account_age_months (angka)    :", sorted(df_clean["account_age_months"].dropna().unique()))
print("customer_rating (1-5)         :", df_clean["customer_rating"].value_counts().sort_index().to_dict())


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

# In[29]:


X = df_model.drop(columns=[TARGET])
y = df_model[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "| Test:", X_test.shape)
print("Proporsi retur train/test:", round(y_train.mean(), 3), "/", round(y_test.mean(), 3))


# ### 3.4 Pipeline preprocessing (anti data leakage)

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

# In[36]:


res = pd.DataFrame(results)
cols = ["Skenario", "Model", "Accuracy", "Precision", "Recall", "F1-score", "CV F1", "Waktu latih (s)"]
res = res[cols]
print(res.round(4).to_string())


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

# 1. **Kualitas data** menjadi tantangan utama: 23% duplikat, placeholder (`?`, `-`, `tidak diisi`), penulisan kategori yang tidak konsisten, nilai di luar rentang, format rusak (`Oct-49`), dan satu kolom leakage (`return_reason`).
# 2. **Direct Modeling** menghasilkan skor yang terlalu optimis (F1 hingga 0,92) karena leakage dan duplikat, sehingga tidak bisa dipercaya.
# 3. **Preprocessing dengan Pipeline** menghasilkan evaluasi yang jujur (F1 0,66–0,70) dan mencegah kebocoran data; SMOTE diterapkan hanya pada data latih.
# 4. **Hyperparameter tuning** dengan `RandomizedSearchCV` + `StratifiedKFold` menaikkan F1 Voting (+0,043) dan Random Forest (+0,023).
# 5. **Model terbaik** adalah **Random Forest hasil tuning** (F1 0,712, precision 0,709, recall 0,715, accuracy 0,855), disimpan bersama seluruh Pipeline untuk aplikasi Streamlit.
# 6. **Faktor utama retur**: jumlah kontak ke layanan dukungan, kenaikan nilai pesanan, skor survei kepuasan, dan rating pelanggan.
