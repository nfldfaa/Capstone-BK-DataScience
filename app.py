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

# Palet warna
INK = "#1E2B27"
MUTED = "#7B837F"
GREEN = "#3F6B5A"
GREEN_SOFT = "#E7EFEA"
ORANGE = "#E8875C"
ORANGE_SOFT = "#FBEBE2"
RED = "#D9534F"
RED_SOFT = "#FBE7E6"
AMBER = "#D99A2B"
AMBER_SOFT = "#FBF1DE"
LINE = "#ECE7DF"

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")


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
    "support_contact_count": "Jumlah kontak ke layanan dukungan",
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
GROUPS = [
    ("person", "Pelanggan", ["customer_segment", "account_age_months", "preferred_contact_channel",
                             "estimated_monthly_spend_usd"]),
    ("support_agent", "Layanan & Kepuasan", ["customer_rating", "survey_satisfaction_score", "support_contact_count"]),
    ("shopping_bag", "Pesanan & Produk", ["product_category", "order_value_band", "order_priority", "payment_method",
                                          "order_amount_hike_pct", "product_weight_kg", "package_size"]),
    ("local_shipping", "Pengiriman", ["shipping_method", "delivery_status", "promised_delivery_days",
                                      "warehouse_processing_hours", "delivery_attempts", "locker_distance_km"]),
]
SCEN_SHORT = {"1. Direct": "Direct", "2. Preprocessing": "Preprocessing", "3. Tuning": "Tuning"}


# ================================================================ gaya
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..500,0..1,0&display=swap');
.ms {{ font-family: 'Material Symbols Rounded'; font-weight: 400; font-style: normal; font-size: 20px;
      line-height: 1; display: inline-block; vertical-align: middle; -webkit-font-smoothing: antialiased; }}

/* kerangka */
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1440px; }}
[data-testid="stSidebar"] {{ background: #1F2B27; }}
[data-testid="stSidebar"] > div:first-child {{ padding-top: 0.5rem; }}
[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,0.08); }}

/* kartu */
div[class*="st-key-card"] {{
  background: #FFFFFF; border: 1px solid {LINE}; border-radius: 20px;
  padding: 22px 24px; box-shadow: 0 1px 2px rgba(30,43,39,.04), 0 10px 30px rgba(30,43,39,.04);
}}
div[class*="st-key-card"] [data-testid="stForm"] {{ border: none; padding: 0; }}

/* tipografi */
.h-title {{ font-size: 2rem; font-weight: 600; color: {INK}; letter-spacing: -0.02em; margin: 0; }}
.h-sub {{ color: {MUTED}; font-size: 1rem; margin-top: 4px; }}
.c-title {{ font-size: 1.15rem; font-weight: 600; color: {INK}; margin: 0; }}
.c-sub {{ color: {MUTED}; font-size: 0.88rem; margin: 2px 0 0 0; }}
.g-title {{ display:flex; align-items:center; gap:8px; font-weight:600; color:{INK}; font-size:0.95rem;
            margin: 6px 0 2px 0; }}
.g-title .ms {{ color: {GREEN}; font-size: 19px; }}

/* chip */
.chip {{ display:inline-flex; align-items:center; gap:6px; padding:8px 14px; border-radius:999px;
        background:#FFFFFF; border:1px solid {LINE}; color:{INK}; font-size:0.85rem; font-weight:500; }}
.chip .dot {{ width:8px; height:8px; border-radius:50%; background:{GREEN}; }}
.pill {{ display:inline-block; padding:3px 12px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
.pill.green {{ background:{GREEN_SOFT}; color:{GREEN}; }}
.pill.orange {{ background:{ORANGE_SOFT}; color:#C9663A; }}
.pill.gray {{ background:#F1EEE8; color:{MUTED}; }}
.pill.red {{ background:{RED_SOFT}; color:{RED}; }}
.pill.amber {{ background:{AMBER_SOFT}; color:#A87414; }}

/* kartu metrik */
.kpi {{ background:#FFFFFF; border:1px solid {LINE}; border-radius:20px; padding:20px 22px;
       box-shadow: 0 1px 2px rgba(30,43,39,.04), 0 10px 30px rgba(30,43,39,.04); height:100%; }}
.kpi-head {{ display:flex; align-items:center; gap:12px; }}
.kpi-icon {{ width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center; }}
.kpi-icon.green {{ background:{GREEN_SOFT}; color:{GREEN}; }}
.kpi-icon.orange {{ background:{ORANGE_SOFT}; color:{ORANGE}; }}
.kpi-label {{ color:#5D6662; font-size:0.98rem; }}
.kpi-body {{ display:flex; align-items:flex-end; justify-content:space-between; margin-top:14px; }}
.kpi-value {{ font-size:2rem; font-weight:600; color:{INK}; letter-spacing:-0.02em; line-height:1.1; }}
.kpi-foot {{ color:{MUTED}; font-size:0.82rem; margin-top:8px; }}
.kpi-foot b {{ color:{GREEN}; font-weight:600; }}
.bars {{ display:flex; align-items:flex-end; gap:5px; height:42px; }}
.bars span {{ width:7px; border-radius:4px; }}

/* hasil prediksi */
.prob {{ font-size:3rem; font-weight:700; letter-spacing:-0.03em; line-height:1; }}
.gauge {{ position:relative; height:12px; border-radius:999px; background:#F1EEE8; margin:18px 0 8px 0; }}
.gauge .fill {{ position:absolute; left:0; top:0; bottom:0; border-radius:999px; }}
.gauge .mark {{ position:absolute; top:-5px; width:2px; height:22px; background:{INK}; }}
.gauge-legend {{ display:flex; justify-content:space-between; color:{MUTED}; font-size:0.78rem; }}
.reco {{ border-radius:14px; padding:14px 16px; font-size:0.9rem; line-height:1.5; margin-top:16px; }}
.empty {{ text-align:center; padding:28px 10px; color:{MUTED}; }}
.empty .ms {{ font-size:44px; color:{ORANGE}; background:{ORANGE_SOFT}; border-radius:16px; padding:14px; }}

/* daftar bar */
.row-list {{ display:flex; flex-direction:column; }}
.row-item {{ display:flex; align-items:center; gap:12px; padding:11px 0; border-bottom:1px solid #F2EEE8; }}
.row-item:last-child {{ border-bottom:none; }}
.row-icon {{ width:36px; height:36px; border-radius:10px; display:flex; align-items:center; justify-content:center; flex:none; }}
.row-main {{ flex:1; min-width:0; }}
.row-name {{ font-weight:600; color:{INK}; font-size:0.9rem; }}
.row-meta {{ color:{MUTED}; font-size:0.8rem; }}
.track {{ height:6px; border-radius:999px; background:#F1EEE8; margin-top:6px; overflow:hidden; }}
.track > div {{ height:100%; border-radius:999px; }}
.row-val {{ font-weight:600; font-size:0.9rem; min-width:56px; text-align:right; }}

/* tabel */
.tbl {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
.tbl th {{ text-align:left; color:{MUTED}; font-weight:500; padding:10px 8px; border-bottom:1px solid {LINE}; }}
.tbl td {{ padding:13px 8px; border-bottom:1px solid #F2EEE8; color:{INK}; vertical-align:middle; }}
.tbl tr:last-child td {{ border-bottom:none; }}
.tbl tr.best td {{ background:#F6FAF7; }}
.tbl .sub {{ color:{MUTED}; font-size:0.78rem; }}
.prog {{ display:flex; align-items:center; gap:10px; }}
.prog .track {{ flex:1; margin:0; min-width:70px; }}

/* confusion matrix */
.cm {{ display:grid; grid-template-columns: 90px 1fr 1fr; gap:8px; align-items:stretch; }}
.cm .lbl {{ color:{MUTED}; font-size:0.8rem; display:flex; align-items:center; }}
.cm .hd {{ color:{MUTED}; font-size:0.8rem; text-align:center; }}
.cm .cell {{ border-radius:14px; padding:16px 10px; text-align:center; }}
.cm .cell .n {{ font-size:1.5rem; font-weight:700; }}
.cm .cell .t {{ font-size:0.75rem; margin-top:2px; }}

/* sidebar */
.brand {{ display:flex; align-items:center; gap:12px; padding:6px 4px 18px 4px; }}
.brand .logo {{ width:40px; height:40px; border-radius:12px; background:{ORANGE}; color:#fff;
               display:flex; align-items:center; justify-content:center; }}
.brand .name {{ color:#FFFFFF; font-weight:700; font-size:1.1rem; letter-spacing:0.02em; line-height:1.1; }}
.brand .tag {{ color:#9FB0A8; font-size:0.78rem; }}
.nav-cap {{ color:#7F918A; font-size:0.72rem; letter-spacing:0.08em; text-transform:uppercase; margin:6px 4px 8px; }}
[data-testid="stSidebar"] [role="radiogroup"] {{ gap: 4px; }}
[data-testid="stSidebar"] [role="radiogroup"] label {{
  width:100%; padding:11px 14px; border-radius:12px; margin:0; cursor:pointer; transition: background .15s;
}}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {{ display:none; }}
[data-testid="stSidebar"] [role="radiogroup"] label p {{ color:#C9D3CE; font-size:0.95rem; }}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: rgba(255,255,255,0.05); }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{ background:#2E3E38; }}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{ color:#FFFFFF; font-weight:600; }}
.id-card {{ margin-top:26px; border-radius:20px; padding:20px;
           background: radial-gradient(120% 90% at 100% 0%, rgba(232,135,92,.55) 0%, rgba(232,135,92,0) 55%),
                       linear-gradient(160deg, #3A4A44 0%, #2A3833 100%);
           border:1px solid rgba(255,255,255,0.08); }}
.id-card .k {{ color:#A9B8B1; font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; margin-top:10px; }}
.id-card .v {{ color:#FFFFFF; font-size:0.92rem; font-weight:500; }}
.id-card .ttl {{ color:#FFFFFF; font-size:1.15rem; font-weight:600; line-height:1.25; }}
.links {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
.links a {{ display:inline-flex; align-items:center; gap:6px; padding:7px 12px; border-radius:999px;
           background:#FFFFFF; color:{INK} !important; font-size:0.8rem; font-weight:600; text-decoration:none; }}
.links a .ms {{ font-size:16px; }}

/* tombol contoh */
div[class*="st-key-preset"] button {{ border-radius:999px; border:1px solid {LINE}; background:#FAF8F4;
                                       color:{INK}; font-size:0.85rem; }}
div[class*="st-key-preset"] button:hover {{ border-color:{ORANGE}; color:{ORANGE}; }}
</style>
""", unsafe_allow_html=True)


# ================================================================ util
def icon(name, size=None):
    style = f' style="font-size:{size}px"' if size else ""
    return f'<span class="ms"{style}>{name}</span>'


def esc(x):
    return html.escape(str(x))


def card_header(title, sub=None, right_html=""):
    sub_html = f'<p class="c-sub">{sub}</p>' if sub else ""
    st.markdown(f"""<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;
        margin-bottom:10px"><div><p class="c-title">{title}</p>{sub_html}</div><div>{right_html}</div></div>""",
                unsafe_allow_html=True)


def mini_bars(values, highlight, color):
    vmax = max(values) or 1
    out = []
    for i, v in enumerate(values):
        h = 10 + 32 * v / vmax
        c = color if i == highlight else ("#D6E3DC" if color == GREEN else "#F6D3C2")
        out.append(f'<span style="height:{h:.0f}px;background:{c}"></span>')
    return f'<div class="bars">{"".join(out)}</div>'


def kpi_card(label, value, icon_name, tone, foot, bars):
    color = GREEN if tone == "green" else ORANGE
    return f"""<div class="kpi"><div class="kpi-head"><div class="kpi-icon {tone}">{icon(icon_name)}</div>
      <div class="kpi-label">{label}</div></div>
      <div class="kpi-body"><div class="kpi-value">{value}</div>{mini_bars(bars, 1, color)}</div>
      <div class="kpi-foot">{foot}</div></div>"""


def kpi_row():
    m = meta["metrics"]
    tuned = comp[comp["Skenario"] == "3. Tuning"].set_index("Model")
    prep = comp[comp["Skenario"] == "2. Preprocessing"].set_index("Model")
    order = ["Logistic Regression", "Random Forest", "Voting (LR+KNN+DT)"]
    best = meta["model_name"]
    specs = [("F1-score", "F1-score", "target", "green"), ("Recall", "Recall", "radar", "orange"),
             ("Precision", "Precision", "verified", "green"), ("Accuracy", "Accuracy", "check_circle", "orange")]
    cols = st.columns(4)
    for col, (label, key, ic, tone) in zip(cols, specs):
        delta = tuned.loc[best, key] - prep.loc[best, key]
        sign = "+" if delta >= 0 else "−"
        foot = f"<b>{sign}{abs(delta):.3f}</b> dibanding sebelum tuning"
        col.markdown(kpi_card(label, f"{m[key]:.3f}", ic, tone, foot, [tuned.loc[o, key] for o in order]),
                     unsafe_allow_html=True)
    st.caption("Grafik kecil di setiap kartu membandingkan tiga model hasil tuning: "
               "Logistic Regression, Random Forest (disorot), dan Voting.")


def default_values():
    d = {c: modes[c] for c in CATEGORICAL_FEATURES}
    for c in NUMERIC_FEATURES:
        d[c] = stats[c]["median"]
    d["order_value_band"] = VALUE_BAND_ORDER[int(round(stats["order_value_band"]["median"]))]
    return d


PRESETS = {
    "Nilai umum (median/modus)": default_values(),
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
    apply_preset("Nilai umum (median/modus)")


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
        return "Tinggi", RED, RED_SOFT, "red"
    if p >= 0.30:
        return "Sedang", AMBER, AMBER_SOFT, "amber"
    return "Rendah", GREEN, GREEN_SOFT, "green"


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


def alt_theme(chart):
    return (chart.configure(background="transparent", font="Inter, sans-serif")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#F1EEE8", domainColor=LINE,
                            tickColor=LINE, labelFontSize=12, titleFontSize=12, titleFontWeight=500)
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="top", labelFontSize=12))


# ================================================================ sidebar
with st.sidebar:
    st.markdown(f"""<div class="brand"><div class="logo">{icon("assignment_return", 22)}</div>
      <div><div class="name">Prediksi Retur</div><div class="tag">Capstone BK Data Science</div></div></div>""",
                unsafe_allow_html=True)
    st.markdown('<div class="nav-cap">Menu</div>', unsafe_allow_html=True)
    PAGES = {
        "prediksi": ":material/online_prediction: Prediksi Pesanan",
        "massal": ":material/upload_file: Prediksi Massal",
        "wawasan": ":material/insights: Wawasan Model",
        "kamus": ":material/menu_book: Kamus Fitur",
    }
    page = st.radio("Menu", list(PAGES), format_func=PAGES.get, label_visibility="collapsed", key="page")
    rows = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>'
                   for k, v in IDENTITAS.items() if k != "Nama")
    st.markdown(f"""<div class="id-card">
      <div class="k" style="margin-top:0">Capstone Project</div>
      <div class="ttl">{esc(IDENTITAS['Nama'])}</div>
      {rows}
      <div class="links">
        <a href="{COLAB_URL}" target="_blank">{icon("code")} Colab</a>
        <a href="{REPO_URL}" target="_blank">{icon("folder_open")} GitHub</a>
        <a href="{KAGGLE_URL}" target="_blank">{icon("database")} Kaggle</a>
      </div></div>""", unsafe_allow_html=True)


# ================================================================ header
TITLES = {
    "prediksi": ("Prediksi Pengajuan Retur", "Isi data pesanan untuk melihat peluang pesanan tersebut diajukan retur."),
    "massal": ("Prediksi Massal", "Unggah file CSV berisi banyak pesanan dan unduh hasil prediksinya."),
    "wawasan": ("Wawasan Model", "Performa model terpilih, perbandingan 9 model, dan fitur yang paling berpengaruh."),
    "kamus": ("Kamus Fitur", "Penjelasan setiap fitur yang dipakai model dan kolom yang tidak dipakai."),
}
h_left, h_right = st.columns([3, 1.3], vertical_alignment="center")
with h_left:
    t, s = TITLES[page]
    st.markdown(f'<p class="h-title">{t}</p><p class="h-sub">{s}</p>', unsafe_allow_html=True)
with h_right:
    st.markdown(f"""<div style="display:flex;justify-content:flex-end;gap:8px;flex-wrap:wrap">
      <span class="chip"><span class="dot"></span>{esc(meta['model_name'])} · {SCEN_SHORT.get(meta['scenario'], meta['scenario'])}</span>
      </div>""", unsafe_allow_html=True)
st.write("")


# ================================================================ halaman: prediksi
def page_prediksi():
    kpi_row()
    st.write("")
    left, right = st.columns([2.05, 1], gap="medium")

    with left:
        with st.container(key="card_form"):
            card_header("Data Pesanan", "Gunakan tombol contoh untuk mengisi form dengan cepat, atau isi sendiri.")
            p1, p2, p3 = st.columns(3)
            for c, name, k in zip((p1, p2, p3), PRESETS, ("preset_a", "preset_b", "preset_c")):
                c.button(name, key=k, on_click=apply_preset, args=(name,), width="stretch")
            with st.form("form_prediksi", border=False):
                for i in range(0, len(GROUPS), 2):
                    cols = st.columns(2, gap="large")
                    for col_box, (ic, title, feats) in zip(cols, GROUPS[i:i + 2]):
                        with col_box:
                            st.markdown(f'<div class="g-title">{icon(ic)}{title}</div>', unsafe_allow_html=True)
                            for f in feats:
                                widget(f)
                submitted = st.form_submit_button("Prediksi", type="primary", width="stretch",
                                                  icon=":material/bolt:")
        if submitted:
            row = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])
            proba = float(model.predict_proba(row)[0, 1])
            st.session_state["result"] = {"row": row, "proba": proba, "exp": explain(row, proba)}

    with right:
        res = st.session_state.get("result")
        with st.container(key="card_result"):
            card_header("Hasil Prediksi", "Peluang pesanan diajukan retur")
            if res is None:
                st.markdown(f"""<div class="empty">{icon("query_stats")}
                    <p style="margin-top:16px;font-weight:600;color:{INK}">Belum ada prediksi</p>
                    <p style="font-size:0.88rem">Isi data pesanan lalu tekan <b>Prediksi</b>. Hasilnya muncul di sini.</p>
                    </div>""", unsafe_allow_html=True)
            else:
                p = res["proba"]
                level, color, soft, pill = risk_level(p)
                verdict = "Berpotensi DIRETUR" if p >= THRESHOLD else "Tidak berpotensi diretur"
                reco = {
                    "Tinggi": "Hubungi pelanggan secara proaktif, pastikan kesesuaian produk sebelum dikirim, "
                              "dan prioritaskan penanganan keluhan yang sudah masuk.",
                    "Sedang": "Pantau pesanan ini, kirim informasi pengiriman yang jelas, dan tanggapi kontak "
                              "pelanggan dengan cepat.",
                    "Rendah": "Proses pesanan seperti biasa.",
                }[level]
                st.markdown(f"""
                  <div style="display:flex;align-items:center;justify-content:space-between">
                    <span class="pill {pill}">Risiko {level}</span>
                    <span style="color:{MUTED};font-size:0.82rem">ambang {THRESHOLD:.0%}</span></div>
                  <div class="prob" style="color:{color};margin-top:14px">{p:.1%}</div>
                  <div style="font-weight:600;color:{INK};margin-top:6px">{verdict}</div>
                  <div class="gauge"><div class="fill" style="width:{p*100:.1f}%;background:{color}"></div>
                    <div class="mark" style="left:{THRESHOLD*100:.0f}%"></div>
                    <div class="mark" style="left:{BASE_RATE*100:.0f}%;background:#B9B4AA"></div></div>
                  <div class="gauge-legend"><span>0%</span><span>rata-rata data {BASE_RATE:.0%} · ambang {THRESHOLD:.0%}</span><span>100%</span></div>
                  <div class="reco" style="background:{soft};color:{INK}"><b>Rekomendasi:</b> {reco}</div>
                """, unsafe_allow_html=True)

        with st.container(key="card_factors"):
            card_header("Faktor Berpengaruh", "Perubahan peluang jika fitur diganti ke nilai umumnya")
            if res is None:
                st.markdown(f'<p class="c-sub">Muncul setelah prediksi dibuat.</p>', unsafe_allow_html=True)
            elif res["exp"].empty:
                st.markdown('<p class="c-sub">Input ini mirip pesanan pada umumnya, tidak ada fitur yang menonjol.</p>',
                            unsafe_allow_html=True)
            else:
                exp = res["exp"]
                vmax = exp["kontribusi"].abs().max()
                items = []
                for _, r in exp.iterrows():
                    up = r["kontribusi"] > 0
                    c, s = (RED, RED_SOFT) if up else (GREEN, GREEN_SOFT)
                    ic = "trending_up" if up else "trending_down"
                    w = 100 * abs(r["kontribusi"]) / vmax
                    items.append(f"""<div class="row-item"><div class="row-icon" style="background:{s};color:{c}">{icon(ic, 19)}</div>
                      <div class="row-main"><div class="row-name">{esc(r['label'])}</div>
                      <div class="row-meta">input {esc(fmt_val(r['nilai_input']))} · umum {esc(fmt_val(r['nilai_umum']))}</div>
                      <div class="track"><div style="width:{w:.0f}%;background:{c}"></div></div></div>
                      <div class="row-val" style="color:{c}">{r['kontribusi']:+.1%}</div></div>""")
                st.markdown(f'<div class="row-list">{"".join(items)}</div>', unsafe_allow_html=True)


# ================================================================ halaman: massal
def page_massal():
    left, right = st.columns([2.05, 1], gap="medium")
    with right:
        with st.container(key="card_howto"):
            card_header("Cara Pakai")
            st.markdown(f"""<div class="row-list">
              <div class="row-item"><div class="row-icon" style="background:{ORANGE_SOFT};color:{ORANGE}">{icon("download", 19)}</div>
                <div class="row-main"><div class="row-name">Unduh template</div><div class="row-meta">Berisi 20 kolom fitur yang dipakai model</div></div></div>
              <div class="row-item"><div class="row-icon" style="background:{GREEN_SOFT};color:{GREEN}">{icon("edit_note", 19)}</div>
                <div class="row-main"><div class="row-name">Isi data pesanan</div><div class="row-meta">Satu baris untuk satu pesanan. Kolom lain seperti order_id boleh ada</div></div></div>
              <div class="row-item"><div class="row-icon" style="background:{ORANGE_SOFT};color:{ORANGE}">{icon("upload", 19)}</div>
                <div class="row-main"><div class="row-name">Unggah dan unduh hasil</div><div class="row-meta">Format berantakan seperti ?, HIGH, atau Oct-49 otomatis dirapikan</div></div></div>
              </div>""", unsafe_allow_html=True)
            template = pd.DataFrame([PRESETS["Contoh berisiko tinggi"], PRESETS["Contoh berisiko rendah"]])[FEATURES]
            st.download_button("Unduh template CSV", template.to_csv(index=False).encode(), "template_pesanan.csv",
                               "text/csv", width="stretch", icon=":material/download:")
    with left:
        with st.container(key="card_upload"):
            card_header("Unggah File CSV", "Prediksi banyak pesanan sekaligus")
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
            st.markdown(f"""<div style="display:flex;gap:10px;flex-wrap:wrap;margin:6px 0 14px 0">
              <span class="chip">{icon("receipt_long", 18)} {len(result):,} pesanan</span>
              <span class="chip" style="color:{RED}">{icon("assignment_return", 18)} {n_ret:,} diprediksi retur</span>
              <span class="chip">{icon("percent", 18)} rata-rata peluang {probs.mean():.1%}</span></div>""",
                        unsafe_allow_html=True)
            st.dataframe(result.sort_values("peluang_retur", ascending=False), width="stretch", height=380,
                         hide_index=True,
                         column_config={"peluang_retur": st.column_config.ProgressColumn(
                             "Peluang retur", min_value=0.0, max_value=1.0, format="percent")})
            st.download_button("Unduh hasil prediksi", result.to_csv(index=False).encode(),
                               "hasil_prediksi_retur.csv", "text/csv", type="primary", icon=":material/download:")


# ================================================================ halaman: wawasan
def page_wawasan():
    kpi_row()
    st.write("")
    left, right = st.columns([2.05, 1], gap="medium")
    with left:
        with st.container(key="card_chart"):
            card_header("Perbandingan F1-score", "Setiap model pada tiga skenario eksperimen")
            df = comp.assign(Skenario=comp["Skenario"].map(SCEN_SHORT))
            bars = alt.Chart(df).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=26).encode(
                x=alt.X("Skenario:N", title=None, sort=list(SCEN_SHORT.values()), axis=alt.Axis(labels=False, ticks=False)),
                y=alt.Y("F1-score:Q", scale=alt.Scale(domain=[0, 1]), title="F1-score"),
                color=alt.Color("Skenario:N", sort=list(SCEN_SHORT.values()),
                                scale=alt.Scale(range=["#CFCAC0", ORANGE, GREEN]), title=None),
                column=alt.Column("Model:N", title=None, header=alt.Header(labelColor=INK, labelFontSize=12,
                                                                          labelOrient="bottom")),
                tooltip=["Model", "Skenario", alt.Tooltip("F1-score:Q", format=".4f")],
            ).properties(width=170, height=230)
            st.altair_chart(alt_theme(bars))
            st.markdown(f"""<div class="reco" style="background:#F7F4EF;margin-top:4px">
              <b>Catatan:</b> skor <i>Direct</i> terlihat tinggi karena memakai <code>return_reason</code>
              (data leakage: alasan retur baru ada setelah retur diajukan) dan data uji masih berisi duplikat
              dari data latih. Karena itu model Direct tidak dipilih.</div>""", unsafe_allow_html=True)
    with right:
        with st.container(key="card_cm"):
            card_header("Confusion Matrix", f"Model terpilih pada {meta['n_test']:,} pesanan data uji")
            cm = np.array(meta["confusion_matrix"])
            cells = [(cm[0, 0], "Benar tidak retur", GREEN, GREEN_SOFT), (cm[0, 1], "Alarm palsu", ORANGE, ORANGE_SOFT),
                     (cm[1, 0], "Retur terlewat", RED, RED_SOFT), (cm[1, 1], "Retur tertangkap", GREEN, GREEN_SOFT)]
            html_cells = [f'<div class="cell" style="background:{s};color:{c}"><div class="n">{n:,}</div>'
                          f'<div class="t">{t}</div></div>' for n, t, c, s in cells]
            st.markdown(f"""<div class="cm">
              <div></div><div class="hd">Prediksi: tidak retur</div><div class="hd">Prediksi: retur</div>
              <div class="lbl">Aktual: tidak retur</div>{html_cells[0]}{html_cells[1]}
              <div class="lbl">Aktual: retur</div>{html_cells[2]}{html_cells[3]}</div>""", unsafe_allow_html=True)

    left2, right2 = st.columns([2.05, 1], gap="medium")
    with left2:
        with st.container(key="card_table"):
            card_header("Perbandingan 9 Model", "3 kategori model × 3 skenario eksperimen")
            tone = {"1. Direct": "gray", "2. Preprocessing": "orange", "3. Tuning": "green"}
            best_f1 = comp[comp["Skenario"] != "1. Direct"]["F1-score"].max()
            trs = []
            for _, r in comp.iterrows():
                is_best = r["Model"] == meta["model_name"] and r["Skenario"] == meta["scenario"]
                f1 = r["F1-score"]
                bar_c = GREEN if is_best else ("#CFCAC0" if r["Skenario"] == "1. Direct" else ORANGE)
                star = f' <span class="pill green" style="margin-left:6px">Terbaik</span>' if is_best else ""
                trs.append(f"""<tr class="{'best' if is_best else ''}">
                  <td><b>{esc(r['Model'])}</b>{star}</td>
                  <td><span class="pill {tone[r['Skenario']]}">{SCEN_SHORT[r['Skenario']]}</span></td>
                  <td>{r['Accuracy']:.3f}</td><td>{r['Precision']:.3f}</td><td>{r['Recall']:.3f}</td>
                  <td><div class="prog"><div class="track"><div style="width:{f1*100:.0f}%;background:{bar_c}"></div></div>
                    <b>{f1:.3f}</b></div></td></tr>""")
            st.markdown(f"""<table class="tbl"><thead><tr><th>Model</th><th>Skenario</th><th>Accuracy</th>
              <th>Precision</th><th>Recall</th><th style="width:28%">F1-score</th></tr></thead>
              <tbody>{''.join(trs)}</tbody></table>""", unsafe_allow_html=True)
    with right2:
        with st.container(key="card_imp"):
            card_header("Fitur Paling Berpengaruh", "Permutation importance: turunnya F1 jika fitur diacak")
            top = imp.head(8)
            vmax = top["penurunan_F1"].max()
            items = []
            for i, r in enumerate(top.itertuples()):
                c, s = (ORANGE, ORANGE_SOFT) if i < 4 else (GREEN, GREEN_SOFT)
                w = max(2, 100 * max(r.penurunan_F1, 0) / vmax)
                items.append(f"""<div class="row-item"><div class="row-icon" style="background:{s};color:{c};font-weight:700">{i+1}</div>
                  <div class="row-main"><div class="row-name">{esc(LABELS.get(r.fitur, r.fitur))}</div>
                  <div class="track"><div style="width:{w:.0f}%;background:{c}"></div></div></div>
                  <div class="row-val" style="color:{INK}">{r.penurunan_F1:.3f}</div></div>""")
            st.markdown(f'<div class="row-list">{"".join(items)}</div>', unsafe_allow_html=True)


# ================================================================ halaman: kamus
def page_kamus():
    left, right = st.columns([2.05, 1], gap="medium")
    with left:
        for ic, title, feats in GROUPS:
            with st.container(key=f"card_dict_{ic}"):
                card_header(f'{icon(ic)} &nbsp;{title}')
                trs = []
                for f in feats:
                    if f in CATEGORICAL_FEATURES:
                        rng = ", ".join(cats[f])
                    elif f == "order_value_band":
                        rng = ", ".join(VALUE_BAND_ORDER)
                    else:
                        rng = f"{stats[f]['min']:g} – {stats[f]['max']:g} (median {stats[f]['median']:g})"
                    trs.append(f"""<tr><td style="width:30%"><b>{esc(LABELS[f])}</b><div class="sub">{f}</div></td>
                      <td>{esc(DESCRIPTIONS[f])}</td><td style="width:30%" class="sub">{esc(rng)}</td></tr>""")
                st.markdown(f"""<table class="tbl"><thead><tr><th>Fitur</th><th>Keterangan</th><th>Nilai di data latih</th></tr></thead>
                  <tbody>{''.join(trs)}</tbody></table>""", unsafe_allow_html=True)
    with right:
        with st.container(key="card_dropped"):
            card_header("Kolom yang Tidak Dipakai", "Dibuang saat preprocessing")
            dropped = [
                ("order_id", "ID unik pesanan, tidak punya makna prediktif.", "gray"),
                ("return_reason", "Data leakage: alasan retur baru ada setelah retur diajukan.", "red"),
                ("order_date", "Tidak menunjukkan pola musiman terhadap retur.", "gray"),
                ("origin_zone_code", "Kode mirip ID dengan lebih dari 10 ribu nilai unik dan 40% kosong.", "gray"),
                ("product_certification", "95% kosong.", "gray"),
                ("customer_city", "Sekitar 100 kota dengan hubungan sangat lemah terhadap retur (Cramér's V 0,07).", "gray"),
            ]
            items = "".join(f"""<div class="row-item"><div class="row-main"><span class="pill {t}">{c}</span>
                <div class="row-meta" style="margin-top:6px">{esc(d)}</div></div></div>""" for c, d, t in dropped)
            st.markdown(f'<div class="row-list">{items}</div>', unsafe_allow_html=True)


{"prediksi": page_prediksi, "massal": page_massal, "wawasan": page_wawasan, "kamus": page_kamus}[page]()
