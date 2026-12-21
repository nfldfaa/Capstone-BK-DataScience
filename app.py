"""Aplikasi Streamlit: Prediksi Pengajuan Retur Pesanan E-Commerce.

Menjalankan lokal:  streamlit run app.py
"""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from retur_utils import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, VALUE_BAND_ORDER  # noqa: F401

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

st.set_page_config(page_title="Prediksi Retur Pesanan", page_icon="📦", layout="wide")


# ----------------------------------------------------------------- loading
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
GROUPS = {
    "👤 Pelanggan": ["customer_segment", "account_age_months", "preferred_contact_channel", "estimated_monthly_spend_usd"],
    "🛒 Pesanan & Produk": ["product_category", "order_value_band", "order_priority", "payment_method",
                           "order_amount_hike_pct", "product_weight_kg", "package_size"],
    "🚚 Pengiriman": ["shipping_method", "delivery_status", "promised_delivery_days", "warehouse_processing_hours",
                     "delivery_attempts", "locker_distance_km"],
    "💬 Layanan & Kepuasan": ["customer_rating", "survey_satisfaction_score", "support_contact_count"],
}

stats = meta["numeric_stats"]
cats = meta["categories"]
modes = meta["category_mode"]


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
        return "Tinggi", "#d1495b"
    if p >= 0.30:
        return "Sedang", "#edae49"
    return "Rendah", "#2e8b57"


def explain(row: pd.DataFrame, p_base: float) -> pd.DataFrame:
    """Pengaruh tiap fitur: ubah satu fitur ke nilai umum (median/modus) lalu lihat perubahan peluang."""
    ref = default_values()
    variants = []
    for f in FEATURES:
        r = row.copy()
        r[f] = ref[f]
        variants.append(r)
    probs = model.predict_proba(pd.concat(variants, ignore_index=True))[:, 1]
    out = pd.DataFrame({"fitur": [LABELS[f] for f in FEATURES],
                        "nilai_input": [str(row.iloc[0][f]) for f in FEATURES],
                        "kontribusi": p_base - probs})
    out = out[out["kontribusi"].abs() > 0.005]
    return out.reindex(out["kontribusi"].abs().sort_values(ascending=False).index).head(8)


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 👤 Identitas")
    st.markdown("\n".join(f"- **{k}:** {v}" for k, v in IDENTITAS.items()))
    st.markdown("---")
    st.markdown("### 📦 Tentang aplikasi")
    st.write("Memprediksi apakah sebuah pesanan e-commerce berpotensi **diajukan retur** oleh pelanggan, "
             "agar tim operasional bisa bertindak lebih awal.")
    st.markdown("---")
    st.markdown(f"**Model:** {meta['model_name']}")
    st.caption(f"Skenario: {meta['scenario']} · dilatih {meta.get('trained_at', '-')}")
    m = meta["metrics"]
    c1, c2 = st.columns(2)
    c1.metric("F1-score", f"{m['F1-score']:.3f}")
    c2.metric("Recall", f"{m['Recall']:.3f}")
    c1.metric("Precision", f"{m['Precision']:.3f}")
    c2.metric("Accuracy", f"{m['Accuracy']:.3f}")
    st.caption(f"Dievaluasi pada {meta['n_test']:,} pesanan data uji. Ambang klasifikasi {THRESHOLD:.0%}.")
    st.markdown("---")
    st.markdown("### 🔗 Tautan")
    st.markdown(f"- [Notebook Google Colab]({COLAB_URL})\n- [Repositori GitHub]({REPO_URL})\n- [Dataset Kaggle]({KAGGLE_URL})")

st.title("Prediksi Pengajuan Retur Pesanan")
st.caption(f"Capstone Project Bimbingan Karir Data Science · {IDENTITAS['Nama']} ({IDENTITAS['NIM']}) · {IDENTITAS['Kode BK']}")

tab_pred, tab_batch, tab_insight, tab_dict = st.tabs(
    ["🔮 Prediksi pesanan", "📄 Prediksi massal (CSV)", "📊 Wawasan model", "📘 Kamus fitur"])

# ----------------------------------------------------------------- tab 1
with tab_pred:
    st.markdown("Isi data pesanan di bawah ini, lalu tekan **Prediksi**. "
                "Gunakan tombol contoh untuk mengisi form secara cepat.")
    b1, b2, b3, _ = st.columns([1.3, 1.3, 1.3, 3])
    for btn_col, name in zip((b1, b2, b3), PRESETS):
        btn_col.button(name, on_click=apply_preset, args=(name,), width="stretch")

    with st.form("form_prediksi"):
        cols = st.columns(4)
        for col_box, (title, feats) in zip(cols, GROUPS.items()):
            with col_box:
                st.markdown(f"**{title}**")
                for f in feats:
                    widget(f)
        submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if submitted:
        row = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])
        proba = float(model.predict_proba(row)[0, 1])
        pred = int(proba >= THRESHOLD)
        level, color = risk_level(proba)

        st.markdown("---")
        r1, r2 = st.columns([1, 1.4])
        with r1:
            verdict = "Berpotensi DIRETUR" if pred else "Tidak berpotensi diretur"
            st.markdown(
                f"""<div style="border-radius:14px;padding:22px;background:{color}18;border:1px solid {color}">
                <div style="font-size:0.9rem;color:#555">Hasil prediksi</div>
                <div style="font-size:1.7rem;font-weight:700;color:{color}">{verdict}</div>
                <div style="font-size:2.6rem;font-weight:800;margin-top:6px">{proba:.1%}</div>
                <div style="color:#555">peluang retur · risiko <b>{level}</b></div>
                <div style="color:#777;font-size:0.85rem;margin-top:8px">
                Rata-rata tingkat retur di data: {BASE_RATE:.0%} · ambang keputusan: {THRESHOLD:.0%}</div>
                </div>""",
                unsafe_allow_html=True)
            gauge = pd.DataFrame({"x": [proba], "y": ["Peluang"]})
            bar = alt.Chart(gauge).mark_bar(color=color, size=26).encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                y=alt.Y("y:N", title=None, axis=None))
            rule = alt.Chart(pd.DataFrame({"x": [THRESHOLD]})).mark_rule(color="black", strokeDash=[4, 3]).encode(x="x:Q")
            base = alt.Chart(pd.DataFrame({"x": [BASE_RATE]})).mark_rule(color="gray").encode(x="x:Q")
            st.altair_chart((bar + rule + base).properties(height=70), width="stretch")
            st.caption("Garis putus-putus = ambang keputusan, garis abu-abu = rata-rata tingkat retur.")

            if level == "Tinggi":
                st.error("**Rekomendasi:** hubungi pelanggan secara proaktif, pastikan kesesuaian produk "
                         "sebelum dikirim, dan prioritaskan penanganan keluhan yang sudah masuk.")
            elif level == "Sedang":
                st.warning("**Rekomendasi:** pantau pesanan ini, kirim informasi pengiriman yang jelas, "
                           "dan tanggapi kontak pelanggan dengan cepat.")
            else:
                st.success("**Rekomendasi:** proses seperti biasa.")
        with r2:
            st.markdown("**Fitur yang paling memengaruhi prediksi ini**")
            exp = explain(row, proba)
            if exp.empty:
                st.info("Input ini mirip dengan pesanan pada umumnya, tidak ada fitur yang menonjol.")
            else:
                exp["arah"] = np.where(exp["kontribusi"] > 0, "Menaikkan peluang retur", "Menurunkan peluang retur")
                chart = alt.Chart(exp).mark_bar().encode(
                    x=alt.X("kontribusi:Q", axis=alt.Axis(format="+%", title="Perubahan peluang retur")),
                    y=alt.Y("fitur:N", sort=None, title=None),
                    color=alt.Color("arah:N", scale=alt.Scale(domain=["Menaikkan peluang retur", "Menurunkan peluang retur"],
                                                              range=["#d1495b", "#2e8b57"]), legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["fitur", "nilai_input", alt.Tooltip("kontribusi:Q", format="+.1%")])
                st.altair_chart(chart.properties(height=300), width="stretch")
                st.caption("Dihitung dengan mengganti satu fitur ke nilai umumnya (median/modus data latih) "
                           "lalu melihat seberapa besar peluang retur berubah.")

# ----------------------------------------------------------------- tab 2
with tab_batch:
    st.markdown("Unggah file CSV berisi banyak pesanan. Kolom mengikuti dataset asli; kolom lain seperti "
                "`order_id` boleh ada dan akan diabaikan. Format yang berantakan (huruf besar/kecil, `?`, `Oct-49`) "
                "otomatis dirapikan oleh Pipeline.")
    template = pd.DataFrame([PRESETS["Contoh berisiko tinggi"], PRESETS["Contoh berisiko rendah"]])[FEATURES]
    st.download_button("Unduh template CSV", template.to_csv(index=False).encode(), "template_pesanan.csv", "text/csv")
    up = st.file_uploader("Pilih file CSV", type="csv")
    if up is not None:
        try:
            data = pd.read_csv(up)
            missing = [f for f in FEATURES if f not in data.columns]
            if missing:
                st.warning(f"Kolom berikut tidak ada dan akan dianggap kosong: {', '.join(missing)}")
            probs = model.predict_proba(data)[:, 1]
            result = data.copy()
            result.insert(0, "peluang_retur", probs.round(4))
            result.insert(1, "prediksi", np.where(probs >= THRESHOLD, "Retur", "Tidak retur"))
            k1, k2, k3 = st.columns(3)
            k1.metric("Jumlah pesanan", f"{len(result):,}")
            k2.metric("Diprediksi retur", f"{(probs >= THRESHOLD).sum():,}")
            k3.metric("Rata-rata peluang retur", f"{probs.mean():.1%}")
            st.dataframe(result.sort_values("peluang_retur", ascending=False), width="stretch", height=380)
            st.download_button("Unduh hasil prediksi", result.to_csv(index=False).encode(), "hasil_prediksi_retur.csv", "text/csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"File tidak dapat diproses: {e}")

# ----------------------------------------------------------------- tab 3
with tab_insight:
    st.subheader("Performa model terpilih pada data uji")
    m = meta["metrics"]
    k = st.columns(4)
    for col_, name in zip(k, ["Accuracy", "Precision", "Recall", "F1-score"]):
        col_.metric(name, f"{m[name]:.3f}")
    if meta.get("best_params"):
        with st.expander("Hyperparameter terbaik"):
            st.json(meta["best_params"])

    c_left, c_right = st.columns([1, 1.4])
    with c_left:
        cm = np.array(meta["confusion_matrix"])
        cm_df = pd.DataFrame([{"Aktual": a, "Prediksi": p, "Jumlah": int(cm[i, j])}
                              for i, a in enumerate(["Tidak retur", "Retur"])
                              for j, p in enumerate(["Tidak retur", "Retur"])])
        heat = alt.Chart(cm_df).mark_rect().encode(
            x=alt.X("Prediksi:N", sort=None), y=alt.Y("Aktual:N", sort=None),
            color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="blues"), legend=None))
        text = alt.Chart(cm_df).mark_text(fontSize=18, fontWeight="bold").encode(
            x=alt.X("Prediksi:N", sort=None), y=alt.Y("Aktual:N", sort=None), text="Jumlah:Q",
            color=alt.condition(alt.datum.Jumlah > cm.max() / 2, alt.value("white"), alt.value("black")))
        st.markdown("**Confusion matrix**")
        st.altair_chart((heat + text).properties(height=260), width="stretch")
    with c_right:
        imp = pd.DataFrame(meta["permutation_importance"])
        imp["label"] = imp["fitur"].map(LABELS)
        st.markdown("**Fitur paling berpengaruh (permutation importance)**")
        chart = alt.Chart(imp.head(12)).mark_bar(color="#e07a5f").encode(
            x=alt.X("penurunan_F1:Q", title="Penurunan F1 jika fitur diacak"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=["label", alt.Tooltip("penurunan_F1:Q", format=".4f")])
        st.altair_chart(chart.properties(height=320), width="stretch")

    st.subheader("Perbandingan 9 model")
    comp = pd.DataFrame(meta["comparison"])
    st.dataframe(comp.style.format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-score", "CV F1"]}, na_rep="-")
                 .highlight_max(subset=["F1-score"], color="#c8e6c9"), width="stretch", hide_index=True)
    long = comp.melt(id_vars=["Skenario", "Model"], value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
                     var_name="Metrik", value_name="Nilai")
    grouped = alt.Chart(long).mark_bar().encode(
        x=alt.X("Skenario:N", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Skenario:N", legend=None, scale=alt.Scale(range=["#bdbdbd", "#81b29a", "#3d405b"])),
        column=alt.Column("Model:N", title=None),
        row=alt.Row("Metrik:N", title=None),
        tooltip=["Model", "Skenario", "Metrik", alt.Tooltip("Nilai:Q", format=".4f")],
    ).properties(width=200, height=110)
    st.altair_chart(grouped)
    st.caption("Skor Direct terlihat tinggi karena memakai `return_reason` (data leakage: alasan retur baru ada "
               "setelah retur diajukan) dan data uji masih mengandung duplikat dari data latih. "
               "Karena itu model Direct tidak dipilih untuk deployment.")

# ----------------------------------------------------------------- tab 4
with tab_dict:
    st.subheader("Fitur yang dipakai model")
    rows = []
    for g, feats in GROUPS.items():
        for f in feats:
            if f in CATEGORICAL_FEATURES:
                rng = ", ".join(cats[f])
            elif f == "order_value_band":
                rng = ", ".join(VALUE_BAND_ORDER)
            else:
                rng = f"{stats[f]['min']:g} - {stats[f]['max']:g} (median {stats[f]['median']:g})"
            rows.append({"Kelompok": g.split(" ", 1)[1], "Kolom": f, "Nama": LABELS[f],
                         "Keterangan": DESCRIPTIONS[f], "Nilai di data latih": rng})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=560)
    st.subheader("Kolom yang tidak dipakai")
    st.markdown("""
- `order_id`: ID unik, tidak punya makna prediktif.
- `return_reason`: **data leakage**, alasan retur baru tersedia setelah retur diajukan.
- `order_date`: tidak menunjukkan pola musiman terhadap retur.
- `origin_zone_code`: kode mirip ID dengan >10 ribu nilai unik dan 40% kosong.
- `product_certification`: 95% kosong.
- `customer_city`: sekitar 100 kota dengan hubungan sangat lemah terhadap retur (Cramér's V 0,07).
""")
