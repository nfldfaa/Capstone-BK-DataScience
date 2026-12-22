"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce.

Menjalankan lokal:  streamlit run app.py
Tampilan (HTML/CSS) ada di ui.py; file ini berisi logika model dan susunan halaman.
"""
import importlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import ui
from retur_utils import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, VALUE_BAND_ORDER

# Streamlit Cloud menjalankan ulang app.py setelah ada commit baru, tetapi modul yang sudah diimpor
# tetap versi lama di memori. Muat ulang ui.py agar tampilan selalu sesuai versi terbaru di GitHub.
ui = importlib.reload(ui)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "model_retur.joblib"
META_PATH = BASE / "model" / "metadata.json"
REPO_URL = "https://github.com/nfldfaa/Capstone-BK-DataScience"
COLAB_URL = "https://colab.research.google.com/github/nfldfaa/Capstone-BK-DataScience/blob/main/Capstone_BK_DS_Prediksi_Retur.ipynb"
KAGGLE_URL = "https://www.kaggle.com/datasets/muhaldo/bk-ds-ecommerce-return"
YOUTUBE_URL = ""  # isi dengan link video presentasi setelah diunggah; selama kosong, tombolnya nonaktif
IDENTITAS = {
    "Nama": "Daffa Naufal Athallah",
    "NIM": "A12.2023.07078",
    "Prodi": "Sistem Informasi",
    "Fakultas": "Teknologi Cerdas",
    "Kode BK": "BK-DS-07",
}
LINKS = [("code", "Notebook Colab", COLAB_URL), ("folder_open", "Repositori GitHub", REPO_URL), ("database", "Dataset Kaggle", KAGGLE_URL),
         ("smart_display", "Video YouTube", YOUTUBE_URL)]

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon=":material/assignment_return:", layout="wide",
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
def html(h):
    """Tampilkan HTML. Baris diratakan agar Markdown tidak menganggap indentasi sebagai blok kode."""
    st.markdown(re.sub(r"\n\s*", " ", h.strip()), unsafe_allow_html=True)


STICK = '[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-stick)'
APP_CSS = """
/* kerangka: layar penuh, latar putih */
.stApp, [data-testid="stAppViewContainer"] { background:#FFFFFF; }
header[data-testid="stHeader"] { display:none; }
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stExpandSidebarButton"] { display:none; }
.block-container, [data-testid="stMainBlockContainer"] { max-width:100% !important; padding:0 24px 32px 24px !important; }
.stApp a:focus-visible, .stApp button:focus-visible { outline:2px solid var(--blue); outline-offset:2px; }

/* bar atas */
div.st-key-topbar { margin:0 -24px; padding:12px 24px; border-bottom:1px solid var(--line); background:#fff;
  position:sticky; top:0; z-index:50; }
div.st-key-topbar [role="radiogroup"] { gap:4px; flex-wrap:nowrap; }
div.st-key-topbar [role="radiogroup"] label { margin:0; padding:10px 14px; cursor:pointer; border-bottom:2px solid transparent;
  transition:background .2s, border-color .2s; }
/* sembunyikan titik bulat radio: hanya teks menu yang tampil */
div.st-key-topbar [role="radiogroup"] label > div:first-child:not(:has(p)),
div.st-key-topbar [data-testid="stRadioOption"] div:has(> div:empty):not(:has(p)),
div.st-key-topbar [role="radiogroup"] input + div:not(:has(p)) { display:none !important; }
div.st-key-topbar [role="radiogroup"] label p { font-family:'JetBrains Mono', monospace; font-size:12px; letter-spacing:.06em;
  text-transform:uppercase; color:var(--t2); white-space:nowrap; }
div.st-key-topbar [role="radiogroup"] label:hover { background:linear-gradient(180deg, rgba(242,242,242,0) 0%, #F2F2F2 100%); }
div.st-key-topbar [role="radiogroup"] label:hover p { color:var(--ink); }
div.st-key-topbar [role="radiogroup"] label:has(input:checked),
div.st-key-topbar [role="radiogroup"] label[data-selected="true"] {
  background:linear-gradient(180deg, rgba(43,78,255,0) 0%, rgba(43,78,255,.03) 45%, rgba(43,78,255,.09) 100%);
  border-bottom-color:#8FA2FF; }
div.st-key-topbar [role="radiogroup"] label:has(input:checked) p,
div.st-key-topbar [role="radiogroup"] label[data-selected="true"] p { color:var(--ink); }
div.st-key-topbar [role="radiogroup"] label:has(input:focus-visible),
div.st-key-topbar [role="radiogroup"] label[data-focus-visible="true"] { outline:2px solid var(--blue); outline-offset:-2px; }
div.st-key-tright [data-testid="stPopover"] button { background:var(--ink); color:#fff; border:none; border-radius:0;
  min-height:40px; padding:0 16px; }
div.st-key-tright [data-testid="stPopover"] button p { font-family:'JetBrains Mono', monospace; font-size:12px;
  letter-spacing:.06em; text-transform:uppercase; color:#fff; }
div.st-key-tright [data-testid="stPopover"] button:hover { background:#333; color:#fff; }
.idrow { display:flex; justify-content:space-between; gap:18px; padding:10px 0; border-bottom:1px solid var(--line); }
.idrow:last-child { border-bottom:none; }
.idrow .v { font-weight:500; text-align:right; font-size:14px; }

/* widget */
.stApp label p, .stApp [data-testid="stWidgetLabel"] p { font-family:'JetBrains Mono', monospace; font-size:11px;
  letter-spacing:.06em; text-transform:uppercase; color:var(--t2); }
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp [data-testid="stNumberInputContainer"] {
  background:var(--panel); border-color:transparent; border-radius:0; min-height:46px; }
.stApp [data-testid="stFileUploaderDropzone"] { background:var(--panel); border-radius:0; border:1px dashed #BDBDBD; }
.stButton button, .stDownloadButton button, .stFormSubmitButton button { border-radius:0; min-height:44px; }
button[data-testid^="stBaseButton-secondary"] { background:#fff; border:1px solid var(--ink); color:var(--ink); }
button[data-testid^="stBaseButton-secondary"] p { font-family:'JetBrains Mono', monospace; font-size:12px; letter-spacing:.06em;
  text-transform:uppercase; }
button[data-testid^="stBaseButton-secondary"]:hover { background:var(--ink); color:#fff; border-color:var(--ink); }
button[data-testid^="stBaseButton-primary"] { background:var(--blue); border:none; color:#fff; min-height:56px;
  clip-path:polygon(0 0, 100% 0, 100% calc(100% - 14px), calc(100% - 14px) 100%, 0 100%); justify-content:flex-start; padding:0 22px; }
button[data-testid^="stBaseButton-primary"] p { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800;
  font-size:17px; text-transform:uppercase; }
button[data-testid^="stBaseButton-primary"]:hover { background:#1E3BE0; color:#fff; }
.stApp [data-testid="stForm"] { border:none; padding:0; }
div.st-key-form { gap:14px; }
div.st-key-cta { background:var(--panel); padding:56px 48px 52px 48px; gap:16px;
  clip-path:polygon(0 0, 100% 0, 100% calc(100% - 18px), calc(100% - 18px) 100%, 0 100%); }
div.st-key-cta button[data-testid^="stBaseButton-secondary"] { background:transparent; }
div.st-key-stick { gap:20px; }

/* baris dua kolom: kolom kiri menempel saat form di-scroll (desktop) */
@media (min-width:1181px) {
  STICK > [data-testid="stColumn"]:has(.st-key-stick) { position:sticky; top:84px; align-self:flex-start; }
}
@supports (animation-timeline: view()) {
  @media (prefers-reduced-motion: no-preference) {
    div.st-key-cta { animation:rv-in linear both; animation-timeline:view(); animation-range:entry 0% cover 30%; }
  }
}
div.st-key-cta button { transition:background-color .3s ease, color .3s ease, translate .35s cubic-bezier(.2,.7,.2,1); }
div.st-key-cta button:hover { translate:0 -1px; }
@media (min-width:1800px) {
  div.st-key-topbar [role="radiogroup"] label p, div.st-key-tright [data-testid="stPopover"] button p { font-size:13.5px; }
  .stApp label p, .stApp [data-testid="stWidgetLabel"] p { font-size:12.5px; }
  button[data-testid^="stBaseButton-secondary"] p { font-size:13.5px; }
  button[data-testid^="stBaseButton-primary"] p { font-size:19px; }
  div.st-key-cta { padding:72px 64px 68px 64px; }
}
@media (max-width:1180px) {
  STICK { flex-wrap:wrap; row-gap:40px; }
  STICK > [data-testid="stColumn"] { flex:1 1 100% !important; width:100% !important; min-width:100% !important; }
  div.st-key-tright [data-testid="stPopover"] button p { display:none; }
  div.st-key-tright .stat { display:none; }
}
@media (max-width:680px) {
  div.st-key-cta { padding:28px 20px 30px 20px; }
  .block-container, [data-testid="stMainBlockContainer"] { padding:0 14px 24px 14px !important; }
  div.st-key-topbar { margin:0 -14px; padding:10px 14px; row-gap:6px; position:static; }
  div.st-key-topbar > div:has(.st-key-tright), div.st-key-topbar > .st-key-tright { order:2; }
  div.st-key-topbar > div:has([role="radiogroup"]) { order:3; flex:1 1 100%; width:100%; }
  div.st-key-topbar [role="radiogroup"] { flex-wrap:wrap; }
  div.st-key-topbar [role="radiogroup"] label { padding:8px 8px; }
}
""".replace("STICK", STICK)
html(f"<style>{ui.FONT_IMPORT}{ui.COMPONENT_CSS}{APP_CSS}</style>")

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
    st.session_state["preset"] = name


def same_as_preset(name):
    """True jika isi form sama persis dengan contoh tersebut."""
    def eq(a, b):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            return str(a) == str(b)
    return all(eq(st.session_state.get(f"in_{k}"), v) for k, v in PRESETS[name].items())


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



# ================================================================ bar atas
PAGES = {"dashboard": "Dashboard", "prediksi": "Prediksi", "massal": "Prediksi massal", "kamus": "Kamus fitur"}

with st.container(key="topbar", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
    st.markdown(re.sub(r"\n\s*", " ", ui.brand("Prediksi Retur")), unsafe_allow_html=True, width="content")
    page = st.radio("Navigasi halaman", list(PAGES), format_func=PAGES.get, horizontal=True,
                    label_visibility="collapsed", key="page")
    with st.container(key="tright", horizontal=True, vertical_alignment="center", width="content", gap="medium"):
        st.markdown('<div class="ui stat"><span class="mono"><span class="dot"></span>Model aktif · F1 '
                    f'{meta["metrics"]["F1-score"]:.3f}</span></div>', unsafe_allow_html=True, width="content")
        with st.popover(IDENTITAS["Nama"], icon=":material/badge:", key="idpop"):
            html('<div class="ui"><div class="mono">[ Identitas mahasiswa ]</div>' + "".join(
                f'<div class="idrow"><span class="mono">{ui.esc(k)}</span><span class="v">{ui.esc(v)}</span></div>'
                for k, v in IDENTITAS.items()) + "</div>")


def gap(px):
    html(f'<div style="height:{px}px"></div>')


def footer():
    gap(96)
    html(ui.footer(IDENTITAS, LINKS))


# ================================================================ halaman: dashboard
def go(target):
    st.session_state["page"] = target


def page_dashboard():
    html(ui.dashboard(meta, comp, imp, LABELS, LINKS, [(t.capitalize(), f) for _, t, _, f in GROUPS]))
    html('<div class="ui dash"><div class="sgap"></div></div>')
    with st.container(key="cta"):
        left, right = st.columns([1.7, 1], gap="large", vertical_alignment="bottom")
        with left:
            html(ui.cta_text())
        with right:
            st.button("› Coba prediksi sekarang", type="primary", width="stretch", on_click=go, args=("prediksi",),
                      key="cta_pred")
            st.button("Prediksi massal dari CSV", width="stretch", on_click=go, args=("massal",), key="cta_mass")
            html(ui.mono("Tanpa login · hasil langsung muncul"))


# ================================================================ halaman: prediksi
def page_prediksi():
    html(ui.page_head("02 / Prediksi · satu pesanan", ["Cek *satu pesanan*,", "lihat peluang", "returnya."],
                      "Isi 20 fitur pesanan atau pakai contoh yang tersedia, lalu tekan prediksi. Model menghitung "
                      "peluang retur, tingkat risiko, dan faktor yang paling memengaruhinya.",
                      [f"Model {meta['model_name']}", f"Ambang keputusan {THRESHOLD:.0%}", "20 fitur input"]))
    gap(56)
    left, right = st.columns([1, 1.25], gap="large")
    res = st.session_state.get("result")
    with left:
        with st.container(key="stick"):
            html(ui.group_head("A", "Isi cepat dengan contoh"))
            keys = dict(zip(PRESETS, ("preset_a", "preset_b", "preset_c")))
            active = keys.get(st.session_state.get("preset"))
            if active:  # contoh yang sedang dipakai ditandai hitam
                html(f"<style>div.st-key-{active} button {{ background:var(--ink); border-color:var(--ink); color:#fff; }}"
                     f"div.st-key-{active} button p {{ color:#fff; }}</style>")
            with st.container(horizontal=True, gap="small", key="presets"):
                for name, k in zip(PRESETS, ("preset_a", "preset_b", "preset_c")):
                    st.button(name, key=k, on_click=apply_preset, args=(name,), width="stretch")
            gap(8)
            html(ui.group_head("B", "Hasil prediksi"))
            html(ui.result_panel(res["proba"] if res else None, THRESHOLD, BASE_RATE,
                                 res["exp"] if res else None, fmt_val))

    with right:
        with st.container(key="form"):
            with st.form("form_prediksi", border=False):
                for gi, (ic, title, hint, feats) in enumerate(GROUPS):
                    if gi:
                        gap(18)
                    html(ui.group_head(f"{gi + 1:02d}", title, "Paling berpengaruh" if hint else None))
                    cols = st.columns(2, gap="medium")
                    for i, f in enumerate(feats):
                        with cols[i % 2]:
                            widget(f)
                gap(10)
                submitted = st.form_submit_button("› Prediksi peluang retur", type="primary", width="stretch")
            html(ui.mono(f"Model {meta['model_name']} · ambang keputusan {THRESHOLD:.0%}"))
        if submitted:
            row = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])
            proba = float(model.predict_proba(row)[0, 1])
            st.session_state["result"] = {"proba": proba, "exp": explain(row, proba)}
            # Jika nilai form sudah diubah manual, tidak ada contoh yang aktif lagi.
            st.session_state["preset"] = next((n for n in PRESETS if same_as_preset(n)), None)
            st.rerun()
        if res:
            html(ui.mobile_result(res["proba"], THRESHOLD))


# ================================================================ halaman: massal
def page_massal():
    html(ui.page_head("03 / Prediksi massal · file CSV", ["Unggah *satu file*,", "prediksi semua", "pesanannya."],
                      "Cocok untuk memeriksa ratusan pesanan sekaligus. Nilai berantakan seperti ?, HIGH, atau Oct-49 "
                      "dirapikan otomatis, lalu setiap baris mendapat peluang retur dan label prediksinya.",
                      ["Format CSV", "20 kolom fitur", "Hasil bisa diunduh"]))
    gap(56)
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(key="stick"):
            html(ui.group_head("A", "Cara pakai"))
            html(ui.steps([
                ("Unduh template", "Berisi 20 kolom fitur yang dipakai model."),
                ("Isi data pesanan", "Satu baris untuk satu pesanan. Kolom lain seperti order_id boleh ada."),
                ("Unggah, lalu unduh hasil", "Setiap baris mendapat peluang retur dan label prediksi."),
            ]))
            template = pd.DataFrame([PRESETS["Contoh berisiko tinggi"], PRESETS["Contoh berisiko rendah"]])[FEATURES]
            st.download_button("Unduh template CSV", template.to_csv(index=False).encode(), "template_pesanan.csv",
                               "text/csv", width="stretch", icon=":material/download:")
    with right:
        with st.container(key="form"):
            html(ui.group_head("01", "Unggah file"))
            up = st.file_uploader("File CSV pesanan", type="csv")
            if up is None:
                html('<div class="ui"><p class="body">Belum ada file. Hasil prediksi akan tampil di sini dalam bentuk '
                     'tabel yang bisa diurutkan dan diunduh.</p></div>')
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
            gap(8)
            html(ui.group_head("02", "Hasil prediksi"))
            html(ui.tags([(f"{len(result):,} pesanan", "ink"), (f"{n_ret:,} diprediksi retur", "red"),
                          (f"Rata-rata peluang {probs.mean():.1%}", "line")]))
            st.dataframe(result.sort_values("peluang_retur", ascending=False), width="stretch", height=420,
                         hide_index=True,
                         column_config={"peluang_retur": st.column_config.ProgressColumn(
                             "Peluang retur", min_value=0.0, max_value=1.0, format="percent")})
            st.download_button("› Unduh hasil prediksi", result.to_csv(index=False).encode(),
                               "hasil_prediksi_retur.csv", "text/csv", type="primary", width="stretch")


# ================================================================ halaman: kamus
DROPPED = [
    ("order_id", "ID unik pesanan, tidak punya makna prediktif."),
    ("return_reason", "Data leakage: alasan retur baru ada setelah retur diajukan."),
    ("order_date", "Tidak menunjukkan pola musiman terhadap retur."),
    ("origin_zone_code", "Kode mirip ID dengan lebih dari 10 ribu nilai unik dan 40% kosong."),
    ("product_certification", "95% kosong."),
    ("customer_city", "Sekitar 100 kota dengan hubungan sangat lemah terhadap retur (Cramér's V 0,07)."),
]


def value_range(f):
    if f == "order_value_band":
        return ", ".join(VALUE_BAND_ORDER)
    if f in CATEGORICAL_FEATURES:
        return ", ".join(cats[f])
    s = stats[f]
    return f"{s['min']:g} sampai {s['max']:g} · median {s['median']:g}"


def page_kamus():
    html(ui.page_head("04 / Kamus fitur · 20 fitur", ["Kenali *20 fitur*", "yang dibaca model."],
                      "Arti setiap kolom yang dipakai model, beserta rentang nilainya di data latih. Kolom yang "
                      "dibuang saat preprocessing dicantumkan di bagian akhir beserta alasannya.",
                      ["4 kelompok fitur", f"{len(DROPPED)} kolom tidak dipakai", "Rentang dari data latih"]))
    for gi, (ic, title, _, feats) in enumerate(GROUPS, 1):
        gap(56 if gi == 1 else 48)
        html(ui.kamus_section(f"{gi:02d}", title, f"{len(feats)} fitur",
                              [(LABELS[f], f, DESCRIPTIONS[f], value_range(f)) for f in feats]))
    gap(48)
    html(ui.kamus_section(f"{len(GROUPS) + 1:02d}", "Tidak dipakai", f"{len(DROPPED)} kolom",
                          [(c, "Dibuang saat preprocessing", d, "") for c, d in DROPPED]))


{"dashboard": page_dashboard, "prediksi": page_prediksi, "massal": page_massal, "kamus": page_kamus}[page]()
footer()
