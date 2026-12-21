"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce.

Menjalankan lokal:  streamlit run app.py
"""
import html
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from retur_utils import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, VALUE_BAND_ORDER

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "model_retur.joblib"
META_PATH = BASE / "model" / "metadata.json"
REPO_URL = "https://github.com/nfldfaa/Capstone-BK-DataScience"
COLAB_URL = "https://colab.research.google.com/github/nfldfaa/Capstone-BK-DataScience/blob/main/Capstone_BK_DS_Prediksi_Retur.ipynb"
KAGGLE_URL = "https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return"
IDENTITAS = {
    "Nama": "Daffa Naufal Athallah",
    "NIM": "A12.2023.07078",
    "Prodi": "Sistem Informasi",
    "Fakultas": "Teknologi Cerdas",
    "Kode BK": "BK-DS-07",
}

# ---------------------------------------------------------------- palet (mengikuti referensi desain)
INK = "#121316"        # hitam utama
TEXT2 = "#5F636E"      # teks sekunder (kontras 5,9:1 di atas putih)
TEXT3 = "#8B8F99"      # teks tersier, hanya untuk label besar/dekoratif
CANVAS = "#E9EBF1"     # latar halaman
SHELL = "#F4F5F9"      # panel utama
CARD = "#FFFFFF"
SOFT = "#F1F2F6"       # isian chip/input
LIME = "#DDF26B"
LIME_SOFT = "#F3FAD0"
MINT = "#CFE6DA"
TEAL = "#5DBFAE"
TEAL_DEEP = "#2F8F7E"
CORAL = "#E5484D"
CORAL_SOFT = "#FDE8E8"
AMBER = "#E0A100"
AMBER_SOFT = "#FDF3D6"
LAVENDER = "#DDE1EE"

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide",
                   initial_sidebar_state="collapsed")


# ================================================================ data
@st.cache_resource(show_spinner="Memuat model...")
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_meta():
    return json.loads(META_PATH.read_text())


model = load_model()
meta = load_meta()
THRESHOLD = meta.get("threshold", 0.5)
BASE_RATE = meta.get("base_return_rate", 0.25)
stats = meta["numeric_stats"]
cats = meta["categories"]
modes = meta["category_mode"]
comp = pd.DataFrame(meta["comparison"])
imp = pd.DataFrame(meta["permutation_importance"])
SCEN_SHORT = {"1. Direct": "Direct", "2. Preprocessing": "Preprocessing", "3. Tuning": "Tuning"}
MODEL_SHORT = {"Logistic Regression": "LR", "Random Forest": "RF", "Voting (LR+KNN+DT)": "Voting"}

LABELS = {
    "customer_segment": "Segmen pelanggan",
    "account_age_months": "Usia akun (bulan)",
    "preferred_contact_channel": "Saluran komunikasi favorit",
    "estimated_monthly_spend_usd": "Estimasi belanja bulanan (USD)",
    "product_category": "Kategori produk",
    "order_value_band": "Rentang nilai pesanan (USD)",
    "order_priority": "Prioritas pesanan",
    "payment_method": "Metode pembayaran",
    "order_amount_hike_pct": "Kenaikan nilai pesanan (%)",
    "product_weight_kg": "Berat produk (kg)",
    "package_size": "Ukuran paket",
    "shipping_method": "Metode pengiriman",
    "delivery_status": "Status pengiriman",
    "promised_delivery_days": "Janji lama pengiriman (hari)",
    "warehouse_processing_hours": "Lama proses di gudang (jam)",
    "delivery_attempts": "Jumlah percobaan pengiriman",
    "locker_distance_km": "Jarak ke loker paket (km)",
    "customer_rating": "Rating pelanggan (1-5)",
    "survey_satisfaction_score": "Skor survei kepuasan (1-10)",
    "support_contact_count": "Kontak ke layanan dukungan",
}
DESCRIPTIONS = {
    "customer_segment": "Jenis pelanggan: Consumer, Small Business, Enterprise, atau Premium.",
    "account_age_months": "Lama akun pelanggan terdaftar. Nilai 0 berarti di bawah 1 bulan, 21 berarti lebih dari 20 bulan.",
    "preferred_contact_channel": "Saluran yang dipilih pelanggan untuk dihubungi.",
    "estimated_monthly_spend_usd": "Perkiraan pengeluaran belanja pelanggan per bulan.",
    "product_category": "Kategori produk yang dipesan.",
    "order_value_band": "Kelompok nilai pesanan. Data asli menulis 10-49 sebagai 'Oct-49' (rusak oleh Excel).",
    "order_priority": "Tingkat prioritas pesanan: Low, Normal, High, Urgent.",
    "payment_method": "Cara pelanggan membayar pesanan.",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan.",
    "product_weight_kg": "Berat produk dalam kilogram.",
    "package_size": "Ukuran paket pengiriman.",
    "shipping_method": "Layanan pengiriman yang dipakai.",
    "delivery_status": "Status pengiriman pesanan.",
    "promised_delivery_days": "Estimasi lama pengiriman yang dijanjikan kepada pelanggan.",
    "warehouse_processing_hours": "Lama pesanan diproses di gudang. Nilai negatif atau di atas 168 jam dianggap tidak valid.",
    "delivery_attempts": "Berapa kali kurir mencoba mengantar pesanan.",
    "locker_distance_km": "Jarak pelanggan ke loker pengambilan paket.",
    "customer_rating": "Rating pelanggan terhadap pesanan. Nilai di luar 1-5 dianggap tidak valid.",
    "survey_satisfaction_score": "Skor kepuasan pelanggan dari survei.",
    "support_contact_count": "Berapa kali pelanggan menghubungi layanan dukungan.",
}
# Urutan kelompok: fitur paling berpengaruh (layanan & kepuasan) diletakkan pertama.
GROUPS = [
    ("support_agent", "Layanan & Kepuasan", "Fitur paling berpengaruh", ["support_contact_count", "survey_satisfaction_score",
                                                                          "customer_rating"]),
    ("person", "Pelanggan", None, ["customer_segment", "account_age_months", "preferred_contact_channel",
                                   "estimated_monthly_spend_usd"]),
    ("shopping_bag", "Pesanan & Produk", None, ["order_amount_hike_pct", "product_category", "order_value_band",
                                                "order_priority", "payment_method", "product_weight_kg", "package_size"]),
    ("local_shipping", "Pengiriman", None, ["shipping_method", "delivery_status", "promised_delivery_days",
                                            "warehouse_processing_hours", "delivery_attempts", "locker_distance_km"]),
]


# ================================================================ gaya
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@300;400;500;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..500,0..1,0&display=swap');
.ms {{ font-family:'Material Symbols Rounded'; font-weight:400; font-style:normal; font-size:20px; line-height:1;
      display:inline-block; vertical-align:middle; -webkit-font-smoothing:antialiased; }}
.lx {{ font-family:'Lexend', sans-serif; }}

/* --- kerangka aplikasi --- */
[data-testid="stAppViewContainer"], .stApp {{ background:{CANVAS}; }}
header[data-testid="stHeader"] {{ background:transparent; height:0; }}
[data-testid="stSidebar"], [data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapsedControl"] {{ display:none; }}
.block-container, [data-testid="stMainBlockContainer"] {{ max-width:1360px; margin:28px auto 40px auto; padding:28px 40px 40px 40px;
  background:{SHELL}; border:6px solid #FFFFFF; border-radius:36px; box-shadow:0 30px 60px rgba(18,19,22,.06); }}
[data-testid="stToolbar"] {{ right:12px; }}

/* --- kartu --- */
div[class*="st-key-card"] {{ background:{CARD}; border-radius:28px; padding:24px 26px; gap:0.9rem; }}
div[class*="st-key-card"] [data-testid="stForm"] {{ border:none; padding:0; }}
div[class*="st-key-cardlav"] {{ background:linear-gradient(165deg, #E4E7F2 0%, {LAVENDER} 100%); }}
div[class*="st-key-cardmint"] {{ background:{MINT}; }}

/* --- tipografi --- */
.crumb {{ display:flex; align-items:center; gap:8px; color:{TEXT2}; font-size:.82rem; }}
.crumb .ms {{ font-size:16px; }}
.h-title {{ font-family:'Lexend',sans-serif; font-weight:300; font-size:2.6rem; letter-spacing:-.02em;
           color:{INK}; margin:6px 0 2px 0; line-height:1.15; }}
.h-sub {{ color:{TEXT2}; font-size:.95rem; margin:0; }}
.c-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; }}
.c-title {{ font-family:'Lexend',sans-serif; font-weight:400; font-size:1.15rem; color:{INK}; margin:0; }}
.c-sub {{ color:{TEXT2}; font-size:.84rem; margin:3px 0 0 0; line-height:1.45; }}
.big {{ font-family:'Lexend',sans-serif; font-weight:300; font-size:2.7rem; letter-spacing:-.03em; color:{INK}; line-height:1; }}
.big .dec {{ color:{TEXT3}; }}
.mini-cap {{ color:{TEXT2}; font-size:.8rem; }}

/* --- elemen kecil --- */
.icbtn {{ width:38px; height:38px; border-radius:50%; background:{SOFT}; color:{INK};
         display:inline-flex; align-items:center; justify-content:center; flex:none; }}
.icbtn .ms {{ font-size:19px; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; padding:5px 12px; border-radius:999px;
        font-size:.78rem; font-weight:500; white-space:nowrap; }}
.pill .ms {{ font-size:15px; }}
.pill.lime {{ background:{LIME}; color:{INK}; }}
.pill.soft {{ background:{SOFT}; color:{INK}; }}
.pill.dark {{ background:{INK}; color:#fff; }}
.pill.teal {{ background:#DDF1EC; color:{TEAL_DEEP}; }}
.pill.coral {{ background:{CORAL_SOFT}; color:#B42318; }}
.pill.amber {{ background:{AMBER_SOFT}; color:#8A6100; }}
.linkpill {{ display:inline-flex; align-items:center; gap:8px; padding:10px 16px; border-radius:999px;
            background:#FFFFFF; color:{INK} !important; text-decoration:none !important; font-size:.84rem;
            border:1px solid #E4E6EC; transition:border-color .15s, background .15s; }}
.linkpill:hover {{ border-color:{INK}; }}
.linkpill:focus-visible {{ outline:2px solid {INK}; outline-offset:2px; }}
.linkpill .ms {{ font-size:18px; }}

/* --- navigasi atas (radio horizontal) --- */
div.st-key-nav [role="radiogroup"] {{ gap:8px; flex-wrap:wrap; }}
div.st-key-nav [role="radiogroup"] label {{ background:#FFFFFF; border:1px solid #E4E6EC; border-radius:999px;
  padding:8px 16px; margin:0; cursor:pointer; transition:background .15s, border-color .15s; }}
div.st-key-nav [role="radiogroup"] label > div:first-child {{ display:none; }}
div.st-key-nav [role="radiogroup"] label p {{ font-size:.86rem; color:{INK}; }}
div.st-key-nav [role="radiogroup"] label:hover {{ border-color:{INK}; }}
div.st-key-nav [role="radiogroup"] label:has(input:checked) {{ background:{INK}; border-color:{INK}; }}
div.st-key-nav [role="radiogroup"] label:has(input:checked) p {{ color:#FFFFFF; }}
div.st-key-nav [role="radiogroup"] label:has(input:focus-visible) {{ outline:2px solid {INK}; outline-offset:2px; }}

.brand {{ display:flex; align-items:center; gap:10px; }}
.brand .logo {{ width:42px; height:42px; border-radius:50%; background:{INK}; color:{LIME};
               display:flex; align-items:center; justify-content:center; }}
.brand .t1 {{ font-family:'Lexend',sans-serif; font-weight:500; color:{INK}; font-size:1rem; line-height:1.1; }}
.brand .t2 {{ color:{TEXT2}; font-size:.75rem; }}

/* --- popover identitas --- */
div.st-key-idpop button {{ border-radius:999px; background:#FFFFFF; border:1px solid #E4E6EC; }}
.idrow {{ display:flex; justify-content:space-between; gap:16px; padding:9px 0; border-bottom:1px solid {SOFT};
         font-size:.88rem; }}
.idrow:last-child {{ border-bottom:none; }}
.idrow .k {{ color:{TEXT2}; }}
.idrow .v {{ color:{INK}; font-weight:500; text-align:right; }}

/* --- tombol --- */
.stButton button, .stDownloadButton button, .stFormSubmitButton button {{ border-radius:999px; }}
button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-primary"] {{
  background:{INK}; border-color:{INK}; color:#FFFFFF; min-height:48px; font-weight:500; }}
button[data-testid="stBaseButton-primaryFormSubmit"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ background:#2A2C31; border-color:#2A2C31; }}
div[class*="st-key-preset"] button {{ background:{SOFT}; border:1px solid transparent; color:{INK}; font-size:.84rem; }}
div[class*="st-key-preset"] button:hover {{ border-color:{INK}; color:{INK}; }}

/* --- input --- */
div[class*="st-key-card"] [data-baseweb="select"] > div,
div[class*="st-key-card"] [data-baseweb="input"] > div,
div[class*="st-key-card"] [data-testid="stNumberInputContainer"] {{ background:{SOFT}; border-color:transparent; border-radius:14px; }}
div[class*="st-key-card"] label p {{ font-size:.84rem; color:{TEXT2}; }}

/* --- kelompok form --- */
.grp {{ display:flex; align-items:center; gap:10px; margin:6px 0 2px 0; }}
.grp .gt {{ font-family:'Lexend',sans-serif; font-weight:400; color:{INK}; font-size:.98rem; }}
.grp .gs {{ margin-left:auto; }}

/* --- hasil: donut --- */
.donut-wrap {{ display:flex; justify-content:center; margin:8px 0 4px 0; }}
.donut {{ width:196px; height:196px; border-radius:50%; display:flex; align-items:center; justify-content:center; }}
.donut .hole {{ width:148px; height:148px; border-radius:50%; background:#FFFFFF; display:flex; flex-direction:column;
               align-items:center; justify-content:center; box-shadow: inset 0 0 0 1px {SOFT}; }}
.donut .pct {{ font-family:'Lexend',sans-serif; font-weight:400; font-size:2.4rem; color:{INK}; letter-spacing:-.03em; line-height:1; }}
.donut .lbl {{ color:{TEXT2}; font-size:.78rem; margin-top:6px; }}
.statrow {{ display:grid; grid-template-columns:repeat(3,1fr); border-top:1px solid {SOFT}; margin-top:16px; padding-top:14px; }}
.statrow > div {{ padding:0 10px; border-left:1px solid {SOFT}; }}
.statrow > div:first-child {{ border-left:none; padding-left:0; }}
.statrow .n {{ font-family:'Lexend',sans-serif; font-size:1.25rem; color:{INK}; }}
.statrow .t {{ color:{TEXT2}; font-size:.76rem; margin-top:2px; }}
.note {{ border-radius:18px; padding:14px 16px; font-size:.87rem; line-height:1.5; color:{INK}; }}
.empty {{ text-align:center; padding:26px 8px 8px 8px; }}
.empty .ring {{ width:150px; height:150px; border-radius:50%; margin:0 auto 18px auto; border:14px solid {SOFT};
               display:flex; align-items:center; justify-content:center; color:{TEXT3}; }}

/* --- daftar faktor --- */
.frow {{ display:grid; grid-template-columns: 1fr 120px 58px; align-items:center; gap:12px; padding:10px 0;
        border-bottom:1px solid {SOFT}; }}
.frow:last-child {{ border-bottom:none; }}
.frow .nm {{ font-size:.88rem; color:{INK}; }}
.frow .mt {{ font-size:.76rem; color:{TEXT2}; margin-top:2px; }}
.trk {{ height:8px; border-radius:999px; background:{SOFT}; overflow:hidden; }}
.trk > div {{ height:100%; border-radius:999px; }}
.frow .val {{ text-align:right; font-family:'Lexend',sans-serif; font-size:.9rem; }}

/* --- bar vertikal (gaya "Activity") --- */
.vbars {{ display:flex; align-items:flex-end; justify-content:space-between; gap:10px; height:150px; margin-top:12px; }}
.vbar {{ flex:1; display:flex; flex-direction:column; align-items:center; gap:8px; height:100%; justify-content:flex-end; }}
.vbar .b {{ width:100%; max-width:44px; border-radius:14px; background:{SOFT}; position:relative; }}
.vbar .b.on {{ background:{LIME}; }}
.vbar .tag {{ position:absolute; top:-30px; left:50%; transform:translateX(-50%); background:{LIME_SOFT};
             border:1px solid {LIME}; border-radius:999px; padding:2px 8px; font-size:.72rem; white-space:nowrap; color:{INK}; }}
.vbar .x {{ color:{TEXT2}; font-size:.74rem; text-align:center; line-height:1.2; }}

/* --- bar horizontal persen (gaya "Virtual cards") --- */
.hb {{ display:grid; grid-template-columns:86px 1fr; align-items:center; gap:12px; margin-top:10px; }}
.hb .k {{ color:{TEXT2}; font-size:.84rem; }}
.hb .v {{ background:{SOFT}; border-radius:14px; padding:10px 14px; font-size:.9rem; color:{INK}; }}

/* --- tabel --- */
.tbl {{ width:100%; border-collapse:collapse; font-size:.87rem; }}
.tbl th {{ text-align:left; color:{TEXT2}; font-weight:400; padding:10px 8px; border-bottom:1px solid {SOFT}; }}
.tbl td {{ padding:12px 8px; border-bottom:1px solid {SOFT}; color:{INK}; vertical-align:middle; }}
.tbl tr:last-child td {{ border-bottom:none; }}
.tbl tr.best td {{ background:{LIME_SOFT}; }}
.tbl tr.best td:first-child {{ border-radius:14px 0 0 14px; }}
.tbl tr.best td:last-child {{ border-radius:0 14px 14px 0; }}
.tbl .sub {{ color:{TEXT2}; font-size:.78rem; }}
.prog {{ display:flex; align-items:center; gap:10px; }}
.prog .trk {{ flex:1; min-width:60px; }}

/* --- confusion matrix --- */
.cm {{ display:grid; grid-template-columns: 84px 1fr 1fr; gap:8px; }}
.cm .hd {{ color:{TEXT2}; font-size:.76rem; text-align:center; padding-bottom:2px; }}
.cm .lb {{ color:{TEXT2}; font-size:.76rem; display:flex; align-items:center; }}
.cm .c {{ border-radius:18px; padding:16px 8px; text-align:center; }}
.cm .c .n {{ font-family:'Lexend',sans-serif; font-size:1.45rem; }}
.cm .c .t {{ font-size:.74rem; margin-top:2px; }}

/* --- langkah --- */
.step {{ display:flex; gap:12px; align-items:flex-start; padding:10px 0; }}
.step .num {{ width:30px; height:30px; border-radius:50%; background:{LIME}; color:{INK}; font-size:.85rem;
             display:flex; align-items:center; justify-content:center; flex:none; font-family:'Lexend',sans-serif; }}
.step .tt {{ color:{INK}; font-size:.9rem; }}
.step .ds {{ color:{TEXT2}; font-size:.8rem; margin-top:2px; line-height:1.45; }}

@media (max-width: 900px) {{
  .block-container, [data-testid="stMainBlockContainer"] {{ margin:0; border-radius:0; border:none; padding:20px 16px 32px 16px; }}
  .h-title {{ font-size:2rem; }}
}}
</style>
""", unsafe_allow_html=True)


# ================================================================ util
def icon(name, size=None):
    style = f' style="font-size:{size}px"' if size else ""
    return f'<span class="ms" aria-hidden="true"{style}>{name}</span>'


def esc(x):
    return html.escape(str(x))


def num_split(value, digits=1, suffix="%"):
    """Format angka besar: bagian desimal ditampilkan lebih pudar (seperti referensi)."""
    s = f"{value:.{digits}f}"
    whole, dec = s.split(".")
    return f'{whole}<span class="dec">.{dec}{suffix}</span>'


def card_head(title, sub=None, right=""):
    sub_html = f'<p class="c-sub">{sub}</p>' if sub else ""
    st.markdown(f'<div class="c-head"><div><p class="c-title">{title}</p>{sub_html}</div><div>{right}</div></div>',
                unsafe_allow_html=True)


def default_values():
    d = {c: modes[c] for c in CATEGORICAL_FEATURES}
    for c in NUMERIC_FEATURES:
        d[c] = stats[c]["median"]
    d["order_value_band"] = VALUE_BAND_ORDER[int(round(stats["order_value_band"]["median"]))]
    return d


PRESETS = {
    "Nilai umum": default_values(),
    "Contoh berisiko tinggi": {
        **default_values(), "account_age_months": 0, "order_priority": "Low", "delivery_status": "Delayed",
        "customer_rating": 2, "survey_satisfaction_score": 2.5, "support_contact_count": 5,
        "order_amount_hike_pct": 12.0, "promised_delivery_days": 12},
    "Contoh berisiko rendah": {
        **default_values(), "account_age_months": 21, "order_priority": "Urgent", "customer_rating": 5,
        "survey_satisfaction_score": 9.0, "support_contact_count": 0, "order_amount_hike_pct": 22.0,
        "promised_delivery_days": 2},
}


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = v
    st.session_state.pop("result", None)


if "in_customer_segment" not in st.session_state:
    apply_preset("Nilai umum")


def widget(col):
    key = f"in_{col}"
    label = LABELS[col]
    help_ = DESCRIPTIONS[col]
    if col == "order_value_band":
        return st.selectbox(label, VALUE_BAND_ORDER, key=key, help=help_)
    if col in CATEGORICAL_FEATURES:
        return st.selectbox(label, cats[col], key=key, help=help_)
    if col == "customer_rating":
        return st.slider(label, 1, 5, key=key, help=help_)
    if col == "delivery_attempts":
        return st.selectbox(label, [1, 2, 3], key=key, help=help_)
    if col in ("account_age_months", "promised_delivery_days", "support_contact_count"):
        lo, hi = int(stats[col]["min"]), int(stats[col]["max"])
        st.session_state[key] = int(st.session_state[key])
        return st.slider(label, lo, max(hi, 10), key=key, help=help_)
    if col in ("survey_satisfaction_score", "order_amount_hike_pct"):
        lo, hi = float(stats[col]["min"]), float(stats[col]["max"])
        st.session_state[key] = float(st.session_state[key])
        return st.slider(label, lo, hi, step=0.1, key=key, help=help_)
    st.session_state[key] = float(st.session_state[key])
    return st.number_input(label, min_value=0.0, step=0.1, key=key, help=help_)


def risk_level(p):
    if p >= THRESHOLD:
        return "Tinggi", CORAL, CORAL_SOFT, "coral"
    if p >= 0.30:
        return "Sedang", AMBER, AMBER_SOFT, "amber"
    return "Rendah", TEAL, "#E6F4F0", "teal"


def explain(row: pd.DataFrame, p_base: float) -> pd.DataFrame:
    """Pengaruh tiap fitur: ubah satu fitur ke nilai umum (median/modus) lalu lihat perubahan peluang."""
    ref = default_values()
    variants = []
    for f in FEATURES:
        r = row.copy()
        r[f] = ref[f]
        variants.append(r)
    probs = model.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
    out = pd.DataFrame({"fitur": FEATURES, "label": [LABELS[f] for f in FEATURES],
                        "nilai_input": [row.iloc[0][f] for f in FEATURES],
                        "nilai_umum": [ref[f] for f in FEATURES],
                        "kontribusi": p_base - probs})
    out = out[out["kontribusi"].abs() > 0.005]
    return out.reindex(out["kontribusi"].abs().sort_values(ascending=False).index).head(6)


def fmt_val(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:g}"
    return str(v)


# ================================================================ header (brand, navigasi, identitas)
PAGES = {
    "prediksi": ":material/online_prediction: Prediksi",
    "massal": ":material/upload_file: Prediksi Massal",
    "wawasan": ":material/insights: Wawasan Model",
    "kamus": ":material/menu_book: Kamus Fitur",
}
TITLES = {
    "prediksi": ("Prediksi Retur Pesanan", "Isi data pesanan, lalu lihat seberapa besar peluang pesanan tersebut diajukan retur."),
    "massal": ("Prediksi Massal", "Unggah file CSV berisi banyak pesanan dan unduh hasil prediksinya."),
    "wawasan": ("Wawasan Model", "Performa model terpilih, perbandingan 9 model, dan faktor yang paling memengaruhi retur."),
    "kamus": ("Kamus Fitur", "Arti setiap fitur yang dipakai model serta kolom yang tidak dipakai."),
}

top_l, top_m, top_r = st.columns([1.15, 3, 1.25], vertical_alignment="center")
with top_l:
    st.markdown(f"""<div class="brand"><div class="logo">{icon("assignment_return", 21)}</div>
      <div><div class="t1">Prediksi Retur</div><div class="t2">Capstone BK Data Science</div></div></div>""",
                unsafe_allow_html=True)
with top_m:
    with st.container(key="nav"):
        page = st.radio("Navigasi", list(PAGES), format_func=PAGES.get, horizontal=True,
                        label_visibility="collapsed", key="page")
with top_r:
    with st.container(key="idpop"):
        with st.popover(f"{IDENTITAS['Nama']}", icon=":material/account_circle:", width="stretch"):
            rows = "".join(f'<div class="idrow"><span class="k">{esc(k)}</span><span class="v">{esc(v)}</span></div>'
                           for k, v in IDENTITAS.items())
            st.markdown(f'<p class="c-title" style="margin-bottom:6px">Identitas</p>{rows}', unsafe_allow_html=True)

st.write("")
t, s = TITLES[page]
title_l, title_r = st.columns([2.2, 1.4], vertical_alignment="bottom")
with title_l:
    st.markdown(f"""<div class="crumb">{icon("folder")} Capstone BK-DS-07 {icon("arrow_forward")} {icon("folder")}
      {t}</div><p class="h-title">{t}</p><p class="h-sub">{s}</p>""", unsafe_allow_html=True)
with title_r:
    st.markdown(f"""<div style="display:flex;gap:8px;justify-content:flex-end;flex-wrap:wrap">
      <a class="linkpill" href="{COLAB_URL}" target="_blank" rel="noopener">{icon("code")} Notebook Colab</a>
      <a class="linkpill" href="{REPO_URL}" target="_blank" rel="noopener">{icon("folder_open")} GitHub</a>
      <a class="linkpill" href="{KAGGLE_URL}" target="_blank" rel="noopener">{icon("database")} Dataset</a>
      </div>""", unsafe_allow_html=True)
st.write("")


# ================================================================ halaman: prediksi
def page_prediksi():
    left, right = st.columns([1.85, 1], gap="medium")

    with left:
        with st.container(key="card_form"):
            card_head("Data Pesanan", "Pilih contoh untuk mengisi form dengan cepat, atau ubah nilainya sendiri.",
                      right=f'<span class="pill soft">{icon("tune")} 20 fitur</span>')
            p1, p2, p3 = st.columns(3)
            for c, name, k in zip((p1, p2, p3), PRESETS, ("preset_a", "preset_b", "preset_c")):
                c.button(name, key=k, on_click=apply_preset, args=(name,), width="stretch")
            with st.form("form_prediksi", border=False):
                for ic, title, hint, feats in GROUPS:
                    hint_html = f'<span class="gs pill lime">{icon("star")} {hint}</span>' if hint else ""
                    st.markdown(f'<div class="grp"><span class="icbtn">{icon(ic)}</span><span class="gt">{title}</span>'
                                f'{hint_html}</div>', unsafe_allow_html=True)
                    cols = st.columns(2, gap="medium")
                    for i, f in enumerate(feats):
                        with cols[i % 2]:
                            widget(f)
                submitted = st.form_submit_button("Prediksi peluang retur", type="primary", width="stretch",
                                                  icon=":material/arrow_outward:")
        if submitted:
            row = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])
            proba = float(model.predict_proba(row)[0, 1])
            st.session_state["result"] = {"proba": proba, "exp": explain(row, proba)}

    with right:
        res = st.session_state.get("result")
        with st.container(key="card_result"):
            if res is None:
                card_head("Hasil Prediksi", "Peluang pesanan diajukan retur")
                st.markdown(f"""<div class="empty"><div class="ring">{icon("query_stats", 40)}</div>
                    <p style="color:{INK};margin:0">Belum ada prediksi</p>
                    <p class="c-sub" style="max-width:260px;margin:6px auto 0 auto">Isi data pesanan di sebelah kiri,
                    lalu tekan <b>Prediksi peluang retur</b>.</p></div>""", unsafe_allow_html=True)
            else:
                p = res["proba"]
                level, color, soft, tone = risk_level(p)
                verdict = "Berpotensi diretur" if p >= THRESHOLD else "Tidak berpotensi diretur"
                card_head("Hasil Prediksi", verdict, right=f'<span class="pill {tone}">Risiko {level}</span>')
                deg = p * 360
                st.markdown(f"""<div class="donut-wrap"><div class="donut"
                    style="background:conic-gradient({color} 0deg {deg:.1f}deg, {SOFT} {deg:.1f}deg 360deg)"
                    role="img" aria-label="Peluang retur {p:.1%}">
                    <div class="hole"><div class="pct">{p*100:.1f}<span style="font-size:1.2rem;color:{TEXT3}">%</span></div>
                    <div class="lbl">peluang retur</div></div></div></div>
                  <div class="statrow">
                    <div><div class="n">{THRESHOLD:.0%}</div><div class="t">Ambang keputusan</div></div>
                    <div><div class="n">{BASE_RATE:.0%}</div><div class="t">Rata-rata retur</div></div>
                    <div><div class="n">{p / BASE_RATE:.1f}×</div><div class="t">Dibanding rata-rata</div></div>
                  </div>""", unsafe_allow_html=True)
                reco = {
                    "Tinggi": "Hubungi pelanggan secara proaktif, pastikan produk sesuai pesanan sebelum dikirim, "
                              "dan prioritaskan keluhan yang sudah masuk.",
                    "Sedang": "Pantau pesanan ini, kirim informasi pengiriman yang jelas, dan tanggapi kontak "
                              "pelanggan dengan cepat.",
                    "Rendah": "Proses pesanan seperti biasa.",
                }[level]
                st.markdown(f'<div class="note" style="background:{soft}"><b>Rekomendasi</b><br>{reco}</div>',
                            unsafe_allow_html=True)

        with st.container(key="card_factors"):
            card_head("Faktor Berpengaruh", "Perubahan peluang jika fitur diganti ke nilai umumnya")
            if res is None:
                st.markdown('<p class="c-sub">Muncul setelah prediksi dibuat.</p>', unsafe_allow_html=True)
            elif res["exp"].empty:
                st.markdown('<p class="c-sub">Input ini mirip pesanan pada umumnya, tidak ada fitur yang menonjol.</p>',
                            unsafe_allow_html=True)
            else:
                exp = res["exp"]
                vmax = exp["kontribusi"].abs().max()
                rows = []
                for _, r in exp.iterrows():
                    up = r["kontribusi"] > 0
                    c = CORAL if up else TEAL
                    w = 100 * abs(r["kontribusi"]) / vmax
                    rows.append(f"""<div class="frow"><div><div class="nm">{esc(r['label'])}</div>
                        <div class="mt">input {esc(fmt_val(r['nilai_input']))} · umum {esc(fmt_val(r['nilai_umum']))}</div></div>
                        <div class="trk"><div style="width:{w:.0f}%;background:{c}"></div></div>
                        <div class="val" style="color:{c}">{r['kontribusi']:+.0%}</div></div>""")
                st.markdown("".join(rows) + f"""<p class="c-sub" style="margin-top:10px">
                    <span style="color:{CORAL}">●</span> menaikkan peluang retur &nbsp;
                    <span style="color:{TEAL}">●</span> menurunkan peluang retur</p>""", unsafe_allow_html=True)


# ================================================================ halaman: massal
def page_massal():
    left, right = st.columns([1.85, 1], gap="medium")
    with right:
        with st.container(key="card_howto"):
            card_head("Cara Pakai")
            steps = [("Unduh template", "Berisi 20 kolom fitur yang dipakai model."),
                     ("Isi data pesanan", "Satu baris untuk satu pesanan. Kolom lain seperti order_id boleh ada."),
                     ("Unggah dan unduh hasil", "Format berantakan seperti ?, HIGH, atau Oct-49 otomatis dirapikan.")]
            st.markdown("".join(f'<div class="step"><div class="num">{i}</div><div><div class="tt">{t}</div>'
                                f'<div class="ds">{d}</div></div></div>' for i, (t, d) in enumerate(steps, 1)),
                        unsafe_allow_html=True)
            template = pd.DataFrame([PRESETS["Contoh berisiko tinggi"], PRESETS["Contoh berisiko rendah"]])[FEATURES]
            st.download_button("Unduh template CSV", template.to_csv(index=False).encode(), "template_pesanan.csv",
                               "text/csv", width="stretch", icon=":material/download:")
    with left:
        with st.container(key="card_upload"):
            card_head("Unggah File CSV", "Prediksi banyak pesanan sekaligus")
            up = st.file_uploader("Pilih file CSV", type="csv", label_visibility="collapsed")
            if up is None:
                return
            try:
                data = pd.read_csv(up)
                missing = [f for f in FEATURES if f not in data.columns]
                if missing:
                    st.warning(f"Kolom berikut tidak ada dan akan dianggap kosong: {', '.join(missing)}")
                probs = model.predict_proba(data)[:, 1]
            except Exception as e:  # noqa: BLE001
                st.error(f"File tidak dapat diproses: {e}")
                return
            result = data.copy()
            result.insert(0, "peluang_retur", probs.round(4))
            result.insert(1, "prediksi", np.where(probs >= THRESHOLD, "Retur", "Tidak retur"))
            n_ret = int((probs >= THRESHOLD).sum())
            st.markdown(f"""<div style="display:flex;gap:8px;flex-wrap:wrap">
              <span class="pill soft">{icon("receipt_long")} {len(result):,} pesanan</span>
              <span class="pill coral">{icon("assignment_return")} {n_ret:,} diprediksi retur</span>
              <span class="pill lime">{icon("percent")} rata-rata peluang {probs.mean():.1%}</span></div>""",
                        unsafe_allow_html=True)
            st.dataframe(result.sort_values("peluang_retur", ascending=False), width="stretch", height=380,
                         hide_index=True,
                         column_config={"peluang_retur": st.column_config.ProgressColumn(
                             "Peluang retur", min_value=0.0, max_value=1.0, format="percent")})
            st.download_button("Unduh hasil prediksi", result.to_csv(index=False).encode(),
                               "hasil_prediksi_retur.csv", "text/csv", type="primary", icon=":material/download:")


# ================================================================ halaman: wawasan
def page_wawasan():
    m = meta["metrics"]
    tuned = comp[comp["Skenario"] == "3. Tuning"].set_index("Model")
    prep = comp[comp["Skenario"] == "2. Preprocessing"].set_index("Model")
    best = meta["model_name"]

    c1, c2, c3, c4 = st.columns([1.05, 1.15, 1.15, 0.95], gap="small")
    with c1:
        with st.container(key="cardlav_model", height="stretch"):
            card_head("Model Terpilih", None, right=f'<span class="pill lime">{icon("bolt")} Tuning</span>')
            st.markdown(f"""<div style="font-family:Lexend;font-size:1.55rem;color:{INK};margin-top:4px">{esc(best)}</div>
              <p class="c-sub">Dipilih karena F1-score tertinggi dengan precision dan recall paling seimbang.</p>
              <div style="margin-top:18px" class="big">{num_split(m['F1-score']*100)}</div>
              <div class="mini-cap" style="margin-top:6px">F1-score pada data uji</div>""", unsafe_allow_html=True)
    with c2:
        with st.container(key="card_f1bars", height="stretch"):
            card_head("F1 per Skenario", f"{esc(best)}")
            rf = comp[comp["Model"] == best].set_index("Skenario")["F1-score"]
            vmax = 1.0
            bars = []
            for sc, label in SCEN_SHORT.items():
                v = rf[sc]
                on = sc == meta["scenario"]
                tag = f'<span class="tag">{v:.3f}</span>' if on else ""
                bars.append(f'<div class="vbar"><div class="b {"on" if on else ""}" style="height:{v/vmax*100:.0f}%">{tag}</div>'
                            f'<div class="x">{label}<br><span style="color:{INK}">{v:.3f}</span></div></div>')
            st.markdown(f'<div class="vbars">{"".join(bars)}</div>', unsafe_allow_html=True)
    with c3:
        with st.container(key="card_pr", height="stretch"):
            d_f1 = tuned.loc[best, "F1-score"] - prep.loc[best, "F1-score"]
            card_head("Precision & Recall", "Keseimbangan dua jenis kesalahan")
            st.markdown(f"""<div class="hb" style="margin-top:18px"><span class="k">Recall</span><span class="v" style="width:{m['Recall']*100:.0f}%">{m['Recall']:.1%}</span></div>
              <div class="mini-cap" style="margin:4px 0 0 98px">retur yang berhasil dikenali</div>
              <div class="hb" style="margin-top:14px"><span class="k">Precision</span><span class="v" style="width:{m['Precision']*100:.0f}%">{m['Precision']:.1%}</span></div>
              <div class="mini-cap" style="margin:4px 0 0 98px">prediksi retur yang benar</div>
              <div class="pill lime" style="margin-top:16px">{icon("trending_up")} F1 naik {d_f1:+.3f} setelah tuning</div>""",
                        unsafe_allow_html=True)
    with c4:
        with st.container(key="cardmint_acc", height="stretch"):
            card_head("Accuracy", None, right=f'<span class="icbtn" style="background:#ffffff99">{icon("check")}</span>')
            st.markdown(f"""<div class="big" style="margin-top:26px">{num_split(m['Accuracy']*100)}</div>
              <div class="mini-cap" style="margin-top:8px;color:#3E4A45">{meta['n_test']:,} pesanan data uji</div>
              <div style="display:flex;justify-content:space-between;margin-top:26px">
                <span class="pill" style="background:#ffffff99">baseline 75%</span>
                <span class="pill" style="background:#ffffff99">ambang {THRESHOLD:.0%}</span></div>""",
                        unsafe_allow_html=True)

    st.write("")
    l2, r2 = st.columns([1.85, 1], gap="medium")
    with l2:
        with st.container(key="card_table"):
            card_head("Perbandingan 9 Model", "3 kategori model × 3 skenario eksperimen, diukur pada data uji",
                      right=f'<span class="pill soft">{icon("table_chart")} 9 model</span>')
            tone = {"1. Direct": "soft", "2. Preprocessing": "teal", "3. Tuning": "lime"}
            trs = []
            for _, r in comp.iterrows():
                is_best = r["Model"] == best and r["Skenario"] == meta["scenario"]
                f1 = r["F1-score"]
                bar_c = INK if is_best else ("#C9CCD4" if r["Skenario"] == "1. Direct" else TEAL)
                badge = f' <span class="pill dark" style="margin-left:6px">Terbaik</span>' if is_best else ""
                trs.append(f"""<tr class="{'best' if is_best else ''}"><td>{esc(r['Model'])}{badge}</td>
                  <td><span class="pill {tone[r['Skenario']]}">{SCEN_SHORT[r['Skenario']]}</span></td>
                  <td>{r['Accuracy']:.3f}</td><td>{r['Precision']:.3f}</td><td>{r['Recall']:.3f}</td>
                  <td><div class="prog"><div class="trk"><div style="width:{f1*100:.0f}%;background:{bar_c}"></div></div>
                  <span class="lx">{f1:.3f}</span></div></td></tr>""")
            st.markdown(f"""<table class="tbl"><thead><tr><th>Model</th><th>Skenario</th><th>Accuracy</th>
              <th>Precision</th><th>Recall</th><th style="width:26%">F1-score</th></tr></thead>
              <tbody>{''.join(trs)}</tbody></table>""", unsafe_allow_html=True)
            st.markdown(f"""<div class="note" style="background:{SOFT};margin-top:12px">{icon("info", 18)}
              Skor <b>Direct</b> tampak tinggi karena memakai <code>return_reason</code> (data leakage: alasan retur
              baru ada setelah retur diajukan) dan data uji masih berisi duplikat dari data latih. Karena itu model
              Direct tidak dipilih.</div>""", unsafe_allow_html=True)
    with r2:
        with st.container(key="card_cm"):
            card_head("Confusion Matrix", f"Model terpilih pada {meta['n_test']:,} pesanan data uji")
            cm = np.array(meta["confusion_matrix"])
            cells = [(cm[0, 0], "Benar tidak retur", "#E6F4F0", TEAL_DEEP), (cm[0, 1], "Alarm palsu", AMBER_SOFT, "#8A6100"),
                     (cm[1, 0], "Retur terlewat", CORAL_SOFT, "#B42318"), (cm[1, 1], "Retur tertangkap", LIME, INK)]
            cc = [f'<div class="c" style="background:{bg};color:{fg}"><div class="n">{n:,}</div><div class="t">{t}</div></div>'
                  for n, t, bg, fg in cells]
            st.markdown(f"""<div class="cm"><div></div><div class="hd">Prediksi: tidak retur</div><div class="hd">Prediksi: retur</div>
              <div class="lb">Aktual: tidak retur</div>{cc[0]}{cc[1]}
              <div class="lb">Aktual: retur</div>{cc[2]}{cc[3]}</div>""", unsafe_allow_html=True)
        with st.container(key="card_imp"):
            card_head("Fitur Paling Berpengaruh", "Turunnya F1 jika nilai fitur diacak (permutation importance)")
            top = imp.head(6)
            vmax = top["penurunan_F1"].max()
            rows = []
            for i, r in enumerate(top.itertuples()):
                w = max(2, 100 * max(r.penurunan_F1, 0) / vmax)
                c = INK if i == 0 else ("#7C808B" if i < 4 else "#C9CCD4")
                rows.append(f"""<div class="frow" style="grid-template-columns:1fr 90px 50px"><div class="nm">{i+1}. {esc(LABELS.get(r.fitur, r.fitur))}</div>
                  <div class="trk"><div style="width:{w:.0f}%;background:{c}"></div></div>
                  <div class="val">{r.penurunan_F1:.3f}</div></div>""")
            st.markdown("".join(rows), unsafe_allow_html=True)


# ================================================================ halaman: kamus
def page_kamus():
    left, right = st.columns([1.85, 1], gap="medium")
    with left:
        for ic, title, _, feats in GROUPS:
            with st.container(key=f"card_dict_{ic}"):
                st.markdown(f'<div class="grp" style="margin:0"><span class="icbtn">{icon(ic)}</span>'
                            f'<span class="gt">{title}</span></div>', unsafe_allow_html=True)
                trs = []
                for f in feats:
                    if f in CATEGORICAL_FEATURES:
                        rng = ", ".join(cats[f])
                    elif f == "order_value_band":
                        rng = ", ".join(VALUE_BAND_ORDER)
                    else:
                        rng = f"{stats[f]['min']:g} – {stats[f]['max']:g} (median {stats[f]['median']:g})"
                    trs.append(f"""<tr><td style="width:30%">{esc(LABELS[f])}<div class="sub">{f}</div></td>
                      <td>{esc(DESCRIPTIONS[f])}</td><td style="width:28%" class="sub">{esc(rng)}</td></tr>""")
                st.markdown(f"""<table class="tbl"><thead><tr><th>Fitur</th><th>Keterangan</th><th>Nilai di data latih</th></tr></thead>
                  <tbody>{''.join(trs)}</tbody></table>""", unsafe_allow_html=True)
    with right:
        with st.container(key="card_dropped"):
            card_head("Kolom yang Tidak Dipakai", "Dibuang saat preprocessing")
            dropped = [
                ("order_id", "ID unik pesanan, tidak punya makna prediktif.", "soft"),
                ("return_reason", "Data leakage: alasan retur baru ada setelah retur diajukan.", "coral"),
                ("order_date", "Tidak menunjukkan pola musiman terhadap retur.", "soft"),
                ("origin_zone_code", "Kode mirip ID dengan lebih dari 10 ribu nilai unik dan 40% kosong.", "soft"),
                ("product_certification", "95% kosong.", "soft"),
                ("customer_city", "Sekitar 100 kota dengan hubungan sangat lemah terhadap retur (Cramér's V 0,07).", "soft"),
            ]
            st.markdown("".join(f'<div style="padding:10px 0;border-bottom:1px solid {SOFT}"><span class="pill {t}">{c}</span>'
                                f'<div class="c-sub" style="margin-top:6px">{esc(d)}</div></div>' for c, d, t in dropped),
                        unsafe_allow_html=True)


{"prediksi": page_prediksi, "massal": page_massal, "wawasan": page_wawasan, "kamus": page_kamus}[page]()
