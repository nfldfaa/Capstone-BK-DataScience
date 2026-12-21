"""Komponen tampilan (HTML + CSS) untuk aplikasi Streamlit Prediksi Retur.

Dipisah dari app.py agar tampilan mudah dirawat. Semua fungsi di sini hanya
menghasilkan string HTML, tanpa memanggil Streamlit.
"""
import html

import numpy as np

# ------------------------------------------------------------------ token desain
INK = "#111214"
TEXT2 = "#5B5F69"      # teks sekunder, kontras 6:1 di atas putih
TEXT3 = "#9A9EA8"      # hanya untuk teks besar / dekoratif
CANVAS = "#EDEFF4"
CARD = "#FFFFFF"
SOFT = "#F2F3F7"
LINE = "#E6E8EE"
LIME = "#DCF36B"
LIME_SOFT = "#F4FBD3"
MINT = "#CDE7DA"
TEAL = "#4FB3A0"
TEAL_SOFT = "#E3F3EF"
TEAL_DEEP = "#22786A"
CORAL = "#E5484D"
CORAL_SOFT = "#FDE9E9"
CORAL_DEEP = "#B42318"
AMBER = "#E3A008"
AMBER_SOFT = "#FDF4DA"
AMBER_DEEP = "#855C00"
LAV_A = "#E8EAF4"
LAV_B = "#D7DCEC"

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?family=Lexend:wght@300;400;500;600&display=swap');\n"
    "@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..500,0..1,0&display=swap');\n"
)

# CSS komponen: dipakai di aplikasi dan di pratinjau.
COMPONENT_CSS = f"""
.ui, .ui * {{ box-sizing:border-box; }}
.ui {{ font-family:'Lexend', 'Inter', sans-serif; color:{INK}; font-weight:300; }}
.ms {{ font-family:'Material Symbols Rounded'; font-weight:400; font-style:normal; font-size:20px; line-height:1;
      display:inline-block; vertical-align:middle; letter-spacing:normal; text-transform:none; white-space:nowrap;
      -webkit-font-smoothing:antialiased; font-feature-settings:'liga'; }}

/* --- header halaman --- */
.ph {{ display:flex; justify-content:space-between; align-items:flex-end; gap:20px; flex-wrap:wrap; }}
.crumb {{ display:flex; align-items:center; gap:8px; color:{TEXT2}; font-size:13px; }}
.crumb .ms {{ font-size:16px; }}
.ptitle {{ font-weight:300; font-size:44px; letter-spacing:-0.02em; line-height:1.1; margin:10px 0 0 0; color:{INK}; }}
.psub {{ color:{TEXT2}; font-size:15px; margin:8px 0 0 0; max-width:640px; line-height:1.5; }}
.ph > div:first-child {{ flex:1 1 420px; min-width:0; }}
.actions {{ display:flex; gap:8px; flex-wrap:wrap; flex:0 0 auto; }}
.abtn {{ display:inline-block; line-height:42px; height:42px; padding:0 16px; white-space:nowrap; border-radius:999px;
        background:{CARD}; color:{INK} !important; text-decoration:none !important; font-size:13px; font-weight:400;
        transition:background .15s; }}
.abtn:hover {{ background:{SOFT}; }}
.abtn:focus-visible {{ outline:2px solid {INK}; outline-offset:2px; }}
.abtn .ms {{ font-size:18px; margin-right:6px; vertical-align:-4px; }}

/* --- bento --- */
.bento {{ display:grid; gap:16px; grid-template-columns:repeat(4, minmax(0,1fr));
          grid-template-areas: "model f1 pr acc" "model cmp cmp donut" "tbl tbl tbl feat"; }}
.tile {{ background:{CARD}; border-radius:28px; padding:22px 24px; min-width:0; }}
.t-model {{ grid-area:model; background:linear-gradient(170deg, {LAV_A} 0%, {LAV_B} 100%); display:flex; flex-direction:column; }}
.t-f1 {{ grid-area:f1; }} .t-pr {{ grid-area:pr; }} .t-acc {{ grid-area:acc; background:{MINT}; }}
.t-cmp {{ grid-area:cmp; }} .t-donut {{ grid-area:donut; }} .t-tbl {{ grid-area:tbl; }} .t-feat {{ grid-area:feat; }}

/* --- isi tile --- */
.th {{ display:flex; justify-content:space-between; align-items:flex-start; gap:10px; }}
.tt {{ font-size:17px; font-weight:400; margin:0; color:{INK}; }}
.ts {{ font-size:12.5px; color:{TEXT2}; margin:4px 0 0 0; line-height:1.45; }}
.circ {{ width:40px; height:40px; border-radius:50%; background:{SOFT}; display:inline-flex; align-items:center;
        justify-content:center; flex:none; color:{INK}; }}
.circ .ms {{ font-size:19px; }}
.circ.w {{ background:rgba(255,255,255,.65); }}
.big {{ white-space:nowrap; font-size:46px; font-weight:300; letter-spacing:-0.03em; line-height:1; color:{INK}; }}
.big .d {{ color:{TEXT3}; }}
.cap {{ font-size:12.5px; color:{TEXT2}; }}
.pill {{ display:inline-block; line-height:30px; height:30px; padding:0 12px; border-radius:999px;
        font-size:12.5px; font-weight:400; white-space:nowrap; }}
.pill .ms {{ font-size:16px; margin-right:4px; vertical-align:-3px; }}
.p-lime {{ background:{LIME}; color:{INK}; }}
.p-soft {{ background:{SOFT}; color:{INK}; }}
.p-dark {{ background:{INK}; color:#fff; }}
.p-white {{ background:rgba(255,255,255,.7); color:{INK}; }}
.p-teal {{ background:{TEAL_SOFT}; color:{TEAL_DEEP}; }}
.p-coral {{ background:{CORAL_SOFT}; color:{CORAL_DEEP}; }}
.p-amber {{ background:{AMBER_SOFT}; color:{AMBER_DEEP}; }}

/* model tile */
.hero-ic {{ width:92px; height:92px; border-radius:28px; background:{INK}; color:{LIME}; display:flex;
           align-items:center; justify-content:center; margin:26px 0 22px 0; box-shadow:0 18px 30px rgba(17,18,20,.18); }}
.hero-ic .ms {{ font-size:46px; }}
.mname {{ font-size:26px; font-weight:400; letter-spacing:-0.01em; }}
.mfoot {{ margin-top:auto; background:rgba(255,255,255,.55); border-radius:22px; padding:16px 18px; }}

/* bar vertikal */
.vb {{ display:flex; align-items:flex-end; gap:10px; height:172px; margin-top:16px; }}
.vb .c {{ flex:1; display:flex; flex-direction:column; align-items:center; justify-content:flex-end; height:100%; gap:8px; }}
.vb .b {{ width:100%; max-width:46px; border-radius:14px; background:#E7E9F0; position:relative; }}
.vb .b.on {{ background:{LIME}; }}
.vb .lab {{ font-size:11.5px; color:{TEXT2}; }}
.vb .tag {{ position:absolute; top:-34px; left:50%; transform:translateX(-50%); background:{LIME}; border-radius:999px;
           padding:4px 9px; font-size:11.5px; color:{INK}; white-space:nowrap; }}
.vb .val {{ position:absolute; top:-22px; left:0; right:0; text-align:center; font-size:11.5px; color:{TEXT2}; }}

/* bar horizontal */
.hrow {{ display:flex; align-items:center; gap:12px; margin-top:12px; }}
.hrow .k {{ width:74px; flex:none; font-size:12.5px; color:{TEXT2}; }}
.hrow .v {{ height:40px; border-radius:14px; background:{SOFT}; display:flex; align-items:center; padding:0 14px;
           font-size:14px; color:{INK}; }}

/* grup bar per model */
.gb {{ display:flex; align-items:flex-end; gap:22px; margin-top:26px; }}
.gb .g {{ flex:1; display:flex; flex-direction:column; align-items:center; height:100%; justify-content:flex-end; gap:10px; }}
.gb .bars {{ display:flex; align-items:flex-end; gap:6px; height:190px; width:100%; justify-content:center; }}
.gb .b {{ width:30%; max-width:34px; border-radius:12px; position:relative; }}
.gb .b span {{ position:absolute; top:-20px; left:50%; transform:translateX(-50%); font-size:11px; color:{TEXT2}; }}
.gb .gl {{ font-size:12.5px; color:{INK}; text-align:center; }}
.legend {{ display:flex; gap:14px; flex-wrap:wrap; font-size:12px; color:{TEXT2}; }}
.legend i {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}

/* donut */
.dn {{ position:relative; width:176px; height:176px; margin:12px auto 0 auto; }}
.dn svg {{ width:100%; height:100%; transform:rotate(-90deg); }}
.dn .ctr {{ position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }}
.dn .pc {{ font-size:36px; font-weight:400; letter-spacing:-0.03em; line-height:1; }}
.dn .pc small {{ font-size:18px; color:{TEXT3}; }}
.dn .cl {{ font-size:11.5px; color:{TEXT2}; margin-top:6px; text-align:center; }}
.stats {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); margin-top:18px; }}
.stats > div {{ padding:0 12px; border-left:1px solid {LINE}; }}
.stats > div:first-child {{ border-left:none; padding-left:0; }}
.stats .n {{ font-size:20px; font-weight:400; }}
.stats .l {{ font-size:11.5px; color:{TEXT2}; margin-top:2px; line-height:1.3; }}

/* tabel */
.tbl {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:12px; }}
.tbl th {{ text-align:left; font-weight:400; color:{TEXT2}; padding:10px; border-bottom:1px solid {LINE}; white-space:nowrap; }}
.tbl td {{ padding:12px 10px; border-bottom:1px solid {SOFT}; vertical-align:middle; }}
.tbl tr:last-child td {{ border-bottom:none; }}
.tbl tr.best td {{ background:{LIME_SOFT}; }}
.tbl .num {{ font-variant-numeric:tabular-nums; }}
.scroll-x {{ overflow-x:auto; }}
.trk {{ height:8px; border-radius:999px; background:{SOFT}; overflow:hidden; }}
.trk > div {{ height:100%; border-radius:999px; }}
.prog {{ display:flex; align-items:center; gap:10px; min-width:150px; }}
.prog .trk {{ flex:1; }}

/* daftar fitur */
.fl {{ margin-top:8px; }}
.fr {{ display:grid; grid-template-columns:22px minmax(0,1fr) 46px; gap:4px 10px; align-items:center; padding:9px 0;
      border-bottom:1px solid {SOFT}; }}
.fr:last-child {{ border-bottom:none; }}
.fr .i {{ font-size:12px; color:{TEXT2}; }}
.fr .n {{ font-size:13px; }}
.fr .v {{ font-size:12.5px; text-align:right; font-variant-numeric:tabular-nums; }}
.fr .trk {{ grid-column:2 / 4; }}

/* kartu hasil prediksi */
.res-empty {{ text-align:center; padding:18px 6px 6px 6px; }}
.res-empty .ring {{ width:150px; height:150px; border-radius:50%; border:16px solid {SOFT}; margin:6px auto 18px auto;
                   display:flex; align-items:center; justify-content:center; color:{TEXT3}; }}
.note {{ border-radius:18px; padding:14px 16px; font-size:13px; line-height:1.55; margin-top:16px; }}
.note b {{ font-weight:500; }}
.legend2 {{ font-size:11.5px; color:{TEXT2}; margin-top:10px; }}

/* langkah */
.step {{ display:flex; gap:12px; padding:10px 0; }}
.step .num {{ width:30px; height:30px; border-radius:50%; background:{LIME}; display:flex; align-items:center;
             justify-content:center; font-size:13px; flex:none; }}
.step .a {{ font-size:14px; font-weight:400; }}
.step .b {{ font-size:12.5px; color:{TEXT2}; margin-top:2px; line-height:1.45; }}
"""


TABLET_RULES = """
  .bento { grid-template-columns:repeat(2, minmax(0,1fr));
           grid-template-areas:"model f1" "model pr" "acc donut" "cmp cmp" "tbl tbl" "feat feat"; }
"""
MOBILE_RULES = """
  .bento { grid-template-columns:minmax(0,1fr);
           grid-template-areas:"model" "f1" "pr" "acc" "donut" "cmp" "tbl" "feat"; }
  .ptitle { font-size:34px; }
  .tile { padding:18px; border-radius:22px; }
  .gb { gap:10px; }
  .tbl .opt { display:none; }
  .prog { min-width:110px; }
"""
COMPONENT_CSS += "@media (max-width: 1180px) {" + TABLET_RULES + "}\n@media (max-width: 680px) {" + MOBILE_RULES + "}\n"


def icon(name, size=None):
    st_ = f' style="font-size:{size}px"' if size else ""
    return f'<span class="ms" aria-hidden="true"{st_}>{name}</span>'


def esc(x):
    return html.escape(str(x))


def split_num(v, digits=1, suffix="%"):
    w, d = f"{v:.{digits}f}".split(".")
    return f'{w}<span class="d">.{d}{suffix}</span>'


def page_header(crumb, title, sub, links):
    acts = "".join(f'<a class="abtn" href="{u}" target="_blank" rel="noopener">{icon(i)} {esc(t)}</a>'
                   for i, t, u in links)
    return f"""<div class="ui ph"><div>
      <div class="crumb">{icon("home")} {esc(crumb)} {icon("arrow_forward")} {icon("folder")} {esc(title)}</div>
      <h1 class="ptitle">{esc(title)}</h1><p class="psub">{esc(sub)}</p></div>
      <div class="actions">{acts}</div></div>"""


def donut_svg(p, color, track=SOFT, stroke=18):
    r = 50 - stroke / 2
    circ = 2 * np.pi * r
    return (f'<svg viewBox="0 0 100 100" role="img" aria-hidden="true">'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="{track}" stroke-width="{stroke}"/>'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="{color}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-dasharray="{circ * p:.2f} {circ:.2f}"/></svg>')


def dashboard(meta, comp, imp, labels):
    """Bento grid halaman Dashboard. comp: DataFrame perbandingan 9 model; imp: permutation importance."""
    m = meta["metrics"]
    best, best_sc = meta["model_name"], meta["scenario"]
    short = {"1. Direct": "Direct", "2. Preprocessing": "Preprocessing", "3. Tuning": "Tuning"}
    mshort = {"Logistic Regression": "Logistic Regression", "Random Forest": "Random Forest",
              "Voting (LR+KNN+DT)": "Voting"}
    prep = comp[(comp["Model"] == best) & (comp["Skenario"] == "2. Preprocessing")]["F1-score"].iloc[0]
    d_f1 = m["F1-score"] - prep
    cm = np.array(meta["confusion_matrix"])
    fp, fn, tp = cm[0, 1], cm[1, 0], cm[1, 1]

    # 1. model
    t_model = f"""<div class="tile t-model">
      <div class="th"><p class="tt">Model Terpilih</p><span class="pill p-lime">{icon("bolt")} Tuning</span></div>
      <div class="hero-ic">{icon("forest")}</div>
      <div class="mname">{esc(best)}</div>
      <p class="ts">Ensemble bagging. Dipilih karena F1-score tertinggi dengan precision dan recall paling seimbang.</p>
      <div class="mfoot" style="margin-top:22px">
        <div class="cap">F1-score pada data uji</div>
        <div class="big" style="margin-top:8px">{split_num(m['F1-score'] * 100)}</div>
        <div class="cap" style="margin-top:8px">{icon("trending_up", 15)} naik {d_f1 * 100:+.1f} poin setelah tuning</div>
      </div></div>"""

    # 2. f1 per skenario (model terbaik)
    rows = comp[comp["Model"] == best].set_index("Skenario")["F1-score"]
    bars = []
    for sc, lab in short.items():
        v = rows[sc]
        on = sc == best_sc
        top = f'<span class="tag">{v:.3f}</span>' if on else f'<span class="val">{v:.3f}</span>'
        bars.append(f'<div class="c"><div class="b {"on" if on else ""}" style="height:{v * 130:.0f}px">{top}</div>'
                    f'<div class="lab">{lab}</div></div>')
    t_f1 = f"""<div class="tile t-f1"><div class="th"><div><p class="tt">F1 per Skenario</p>
      <p class="ts">{esc(best)}</p></div><span class="circ">{icon("bar_chart")}</span></div>
      <div class="vb">{"".join(bars)}</div></div>"""

    # 3. precision & recall
    t_pr = f"""<div class="tile t-pr"><div class="th"><div><p class="tt">Precision & Recall</p>
      <p class="ts">Keseimbangan dua jenis kesalahan</p></div><span class="circ">{icon("balance")}</span></div>
      <div class="cap" style="margin-top:16px">Recall · retur yang berhasil dikenali</div>
      <div class="hrow" style="margin-top:6px"><div class="v" style="width:{m['Recall'] * 100:.0f}%">{m['Recall']:.1%}</div></div>
      <div class="cap" style="margin-top:14px">Precision · prediksi retur yang benar</div>
      <div class="hrow" style="margin-top:6px"><div class="v" style="width:{m['Precision'] * 100:.0f}%">{m['Precision']:.1%}</div></div>
      </div>"""

    # 4. accuracy (mint)
    t_acc = f"""<div class="tile t-acc"><div class="th"><p class="tt">Accuracy</p>
      <span class="circ w">{icon("verified")}</span></div>
      <div class="big" style="margin-top:34px">{split_num(m['Accuracy'] * 100)}</div>
      <div class="cap" style="margin-top:8px;color:#3B4A44">dari {meta['n_test']:,} pesanan data uji</div>
      <div style="display:flex;justify-content:space-between;gap:8px;margin-top:30px;flex-wrap:wrap">
        <span class="pill p-white">baseline 75%</span><span class="pill p-white">ambang {meta['threshold']:.0%}</span></div></div>"""

    # 5. perbandingan F1 9 model (grup bar)
    colors = {"1. Direct": "#D5D8E0", "2. Preprocessing": TEAL, "3. Tuning": LIME}
    groups = []
    for mdl in ["Logistic Regression", "Random Forest", "Voting (LR+KNN+DT)"]:
        sub = comp[comp["Model"] == mdl].set_index("Skenario")
        bs = "".join(f'<div class="b" style="height:{sub.loc[sc, "F1-score"] * 165:.0f}px;background:{colors[sc]}'
                     f'{";outline:2px solid " + INK if (mdl == best and sc == best_sc) else ""}">'
                     f'<span>{sub.loc[sc, "F1-score"]:.2f}</span></div>' for sc in short)
        groups.append(f'<div class="g"><div class="bars">{bs}</div><div class="gl">{mshort[mdl]}</div></div>')
    legend = "".join(f'<span><i style="background:{colors[sc]}"></i>{lab}</span>' for sc, lab in short.items())
    t_cmp = f"""<div class="tile t-cmp"><div class="th"><div><p class="tt">Perbandingan F1-score</p>
      <p class="ts">3 kategori model × 3 skenario eksperimen</p></div><div class="legend">{legend}</div></div>
      <div class="gb">{"".join(groups)}</div>
      <p class="ts" style="margin-top:14px">{icon("info", 15)} Skor Direct tampak tinggi karena memakai
      <b>return_reason</b> (data leakage) dan data uji masih berisi duplikat, sehingga tidak dipilih.</p></div>"""

    # 6. donut: retur yang tertangkap
    rec = tp / (tp + fn)
    t_donut = f"""<div class="tile t-donut"><div class="th"><div><p class="tt">Retur Tertangkap</p>
      <p class="ts">Dari {tp + fn:,} pesanan retur di data uji</p></div><span class="circ">{icon("target")}</span></div>
      <div class="dn">{donut_svg(rec, TEAL)}<div class="ctr"><div class="pc">{rec * 100:.0f}<small>%</small></div>
      <div class="cl">tertangkap</div></div></div>
      <div class="stats"><div><div class="n">{tp:,}</div><div class="l">Tertangkap</div></div>
        <div><div class="n">{fn:,}</div><div class="l">Terlewat</div></div>
        <div><div class="n">{fp:,}</div><div class="l">Alarm palsu</div></div></div></div>"""

    # 7. tabel 9 model
    tone = {"1. Direct": "p-soft", "2. Preprocessing": "p-teal", "3. Tuning": "p-lime"}
    trs = []
    for _, r in comp.iterrows():
        is_best = r["Model"] == best and r["Skenario"] == best_sc
        bc = INK if is_best else ("#D5D8E0" if r["Skenario"] == "1. Direct" else TEAL)
        badge = ' <span class="pill p-dark" style="height:24px;line-height:24px;margin-left:6px">Terbaik</span>' if is_best else ""
        trs.append(f"""<tr class="{'best' if is_best else ''}"><td>{esc(r['Model'])}{badge}</td>
          <td><span class="pill {tone[r['Skenario']]}" style="height:26px;line-height:26px">{short[r['Skenario']]}</span></td>
          <td class="num opt">{r['Accuracy']:.3f}</td><td class="num opt">{r['Precision']:.3f}</td><td class="num opt">{r['Recall']:.3f}</td>
          <td><div class="prog"><div class="trk"><div style="width:{r['F1-score'] * 100:.0f}%;background:{bc}"></div></div>
          <span class="num">{r['F1-score']:.3f}</span></div></td></tr>""")
    t_tbl = f"""<div class="tile t-tbl"><div class="th"><div><p class="tt">Hasil 9 Model</p>
      <p class="ts">Diukur pada data uji yang sama untuk setiap skenario</p></div><span class="circ">{icon("table_chart")}</span></div>
      <div class="scroll-x"><table class="tbl"><thead><tr><th>Model</th><th>Skenario</th><th class="opt">Accuracy</th><th class="opt">Precision</th>
      <th class="opt">Recall</th><th>F1-score</th></tr></thead><tbody>{"".join(trs)}</tbody></table></div></div>"""

    # 8. fitur paling berpengaruh
    top = imp.head(8)
    vmax = top["penurunan_F1"].max()
    frs = []
    for i, r in enumerate(top.itertuples(), 1):
        w = max(2, 100 * max(r.penurunan_F1, 0) / vmax)
        c = INK if i == 1 else (TEAL if i <= 4 else "#C9CDD6")
        frs.append(f'<div class="fr"><span class="i">{i:02d}</span><span class="n">{esc(labels.get(r.fitur, r.fitur))}</span>'
                   f'<span class="v">{r.penurunan_F1:.3f}</span><div class="trk"><div style="width:{w:.0f}%;background:{c}">'
                   f'</div></div></div>')
    t_feat = f"""<div class="tile t-feat"><div class="th"><div><p class="tt">Faktor Paling Berpengaruh</p>
      <p class="ts">Turunnya F1 jika nilai fitur diacak</p></div><span class="circ">{icon("insights")}</span></div>
      <div class="fl">{"".join(frs)}</div></div>"""

    return f'<div class="ui bento">{t_model}{t_f1}{t_pr}{t_acc}{t_cmp}{t_donut}{t_tbl}{t_feat}</div>'


RISK = {
    "Tinggi": (CORAL, CORAL_SOFT, "p-coral",
               "Hubungi pelanggan secara proaktif, pastikan produk sesuai pesanan sebelum dikirim, dan prioritaskan keluhan yang sudah masuk."),
    "Sedang": (AMBER, AMBER_SOFT, "p-amber",
               "Pantau pesanan ini, kirim informasi pengiriman yang jelas, dan tanggapi kontak pelanggan dengan cepat."),
    "Rendah": (TEAL, TEAL_SOFT, "p-teal", "Proses pesanan seperti biasa."),
}


def risk_level(p, threshold):
    if p >= threshold:
        return "Tinggi"
    if p >= 0.30:
        return "Sedang"
    return "Rendah"


def result_card(p, threshold, base_rate):
    if p is None:
        return f"""<div class="ui"><div class="th"><div><p class="tt">Hasil Prediksi</p>
          <p class="ts">Peluang pesanan diajukan retur</p></div><span class="circ">{icon("donut_large")}</span></div>
          <div class="res-empty"><div class="ring">{icon("query_stats", 38)}</div>
          <div style="font-size:15px;font-weight:400">Belum ada prediksi</div>
          <p class="ts" style="max-width:250px;margin:6px auto 0 auto">Isi data pesanan, lalu tekan
          <b>Prediksi peluang retur</b>. Hasilnya muncul di sini.</p></div></div>"""
    level = risk_level(p, threshold)
    color, soft, pill, reco = RISK[level]
    verdict = "Berpotensi diretur" if p >= threshold else "Tidak berpotensi diretur"
    return f"""<div class="ui"><div class="th"><div><p class="tt">Hasil Prediksi</p><p class="ts">{verdict}</p></div>
      <span class="pill {pill}">Risiko {level}</span></div>
      <div class="dn" style="width:190px;height:190px">{donut_svg(p, color)}<div class="ctr">
        <div class="pc">{p * 100:.1f}<small>%</small></div><div class="cl">peluang retur</div></div></div>
      <div class="stats"><div><div class="n">{threshold:.0%}</div><div class="l">Ambang keputusan</div></div>
        <div><div class="n">{base_rate:.0%}</div><div class="l">Rata-rata retur</div></div>
        <div><div class="n">{p / base_rate:.1f}×</div><div class="l">Dibanding rata-rata</div></div></div>
      <div class="note" style="background:{soft}"><b>Rekomendasi.</b> {reco}</div></div>"""


def factors_card(exp, fmt):
    head = f"""<div class="th"><div><p class="tt">Faktor Berpengaruh</p>
      <p class="ts">Perubahan peluang jika fitur diganti ke nilai umumnya</p></div><span class="circ">{icon("tune")}</span></div>"""
    if exp is None:
        return f'<div class="ui">{head}<p class="ts" style="margin-top:12px">Muncul setelah prediksi dibuat.</p></div>'
    if exp.empty:
        return (f'<div class="ui">{head}<p class="ts" style="margin-top:12px">Input ini mirip pesanan pada umumnya, '
                f'tidak ada fitur yang menonjol.</p></div>')
    vmax = exp["kontribusi"].abs().max()
    rows = []
    for _, r in exp.iterrows():
        up = r["kontribusi"] > 0
        c = CORAL if up else TEAL
        w = 100 * abs(r["kontribusi"]) / vmax
        rows.append(f'<div class="fr" style="grid-template-columns:minmax(0,1fr) 56px"><span class="n">{esc(r["label"])}'
                    f'<span class="ts" style="display:block;margin-top:2px">input {esc(fmt(r["nilai_input"]))} · '
                    f'umum {esc(fmt(r["nilai_umum"]))}</span></span><span class="v" style="color:{c}">'
                    f'{r["kontribusi"]:+.0%}</span><div class="trk" style="grid-column:1 / 3"><div style="width:{w:.0f}%;'
                    f'background:{c}"></div></div></div>')
    return (f'<div class="ui">{head}<div class="fl">{"".join(rows)}</div><div class="legend2">'
            f'<span style="color:{CORAL}">●</span> menaikkan peluang retur &nbsp; <span style="color:{TEAL}">●</span> '
            f'menurunkan peluang retur</div></div>')


def steps_html(steps):
    return '<div class="ui">' + "".join(
        f'<div class="step"><div class="num">{i}</div><div><div class="a">{esc(a)}</div><div class="b">{esc(b)}</div></div></div>'
        for i, (a, b) in enumerate(steps, 1)) + "</div>"


# ------------------------------------------------------------------ kerangka: brand, footer, kamus
EXTRA_CSS = f"""
.brand {{ display:flex; align-items:center; gap:12px; }}
.brand .lg {{ width:44px; height:44px; border-radius:50%; background:{INK}; color:{LIME}; display:flex;
             align-items:center; justify-content:center; flex:none; }}
.brand .lg .ms {{ font-size:22px; }}
.brand .t1 {{ font-size:16px; font-weight:500; line-height:1.15; color:{INK}; white-space:nowrap; }}
.brand .t2 {{ font-size:12px; color:{TEXT2}; white-space:nowrap; }}

.foot {{ background:{INK}; color:#fff; border-radius:28px; padding:26px 28px; display:grid; gap:22px;
        grid-template-columns:minmax(0,1.3fr) minmax(0,2fr); align-items:center; }}
.foot .h {{ font-size:20px; font-weight:400; }}
.foot .s {{ font-size:12.5px; color:#B7BAC3; margin-top:6px; line-height:1.5; }}
.foot .ids {{ display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:10px; }}
.foot .id {{ background:#1F2024; border-radius:18px; padding:12px 14px; min-width:0; }}
.foot .id .k {{ font-size:11.5px; color:#9EA2AC; }}
.foot .id .v {{ font-size:13.5px; margin-top:4px; overflow-wrap:anywhere; }}
.foot .lk {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:16px; }}
.foot .lk a {{ display:inline-block; height:36px; line-height:36px; padding:0 14px; border-radius:999px; background:{LIME};
              color:{INK} !important; text-decoration:none !important; font-size:12.5px; }}
.foot .lk a:hover {{ background:#E8F99A; }}
.foot .lk a .ms {{ font-size:16px; margin-right:6px; vertical-align:-3px; }}

.kgroup {{ display:flex; align-items:center; gap:12px; flex:1 1 auto; min-width:0; }}
.th > .pill {{ flex:none; }}
.kt {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
.kt th {{ text-align:left; font-weight:400; color:{TEXT2}; padding:10px; border-bottom:1px solid {LINE}; }}
.kt td {{ padding:12px 10px; border-bottom:1px solid {SOFT}; vertical-align:top; line-height:1.5; }}
.kt tr:last-child td {{ border-bottom:none; }}
.kt .code {{ font-size:11.5px; color:{TEXT2}; font-family:ui-monospace, monospace; }}
.drop {{ padding:12px 0; border-bottom:1px solid {SOFT}; }}
.drop:last-child {{ border-bottom:none; }}
.drop .code {{ font-family:ui-monospace, monospace; font-size:12.5px; }}
@media (max-width:1180px) {{ .foot {{ grid-template-columns:minmax(0,1fr); }} }}
@media (max-width:1180px) and (min-width:681px) {{ .brand .t2 {{ display:none; }} }}
@media (max-width:680px) {{
  .foot {{ padding:20px; border-radius:22px; }}
  .foot .ids {{ grid-template-columns:repeat(2, minmax(0,1fr)); }}
  .kt thead {{ display:none; }}
  .kt tr {{ display:block; padding:10px 0; border-bottom:1px solid {SOFT}; }}
  .kt td {{ display:block; border:none; padding:3px 0; width:auto !important; }}
}}
"""
COMPONENT_CSS += EXTRA_CSS


def brand(title, sub, ic="assignment_return"):
    return (f'<div class="ui brand"><div class="lg">{icon(ic)}</div><div><div class="t1">{esc(title)}</div>'
            f'<div class="t2">{esc(sub)}</div></div></div>')


def footer(identitas, links):
    ids = "".join(f'<div class="id"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
                  for k, v in identitas.items())
    lk = "".join(f'<a href="{u}" target="_blank" rel="noopener">{icon(i)}{esc(t)}</a>' for i, t, u in links)
    return (f'<div class="ui foot"><div><div class="h">Capstone Bimbingan Karir Data Science</div>'
            f'<div class="s">Prediksi pengajuan retur pesanan e-commerce dengan machine learning.</div>'
            f'<div class="lk">{lk}</div></div><div class="ids">{ids}</div></div>')


def section_title(ic, title, sub=None, right=""):
    sub_html = f'<p class="ts">{esc(sub)}</p>' if sub else ""
    return (f'<div class="ui th"><div class="kgroup"><span class="circ">{icon(ic)}</span><div><p class="tt">{esc(title)}</p>'
            f'{sub_html}</div></div>{right}</div>')


def kamus_table(rows):
    """rows: list of (label, code, desc, range)."""
    trs = "".join(f'<tr><td style="width:28%">{esc(a)}<div class="code">{esc(b)}</div></td><td>{esc(c)}</td>'
                  f'<td style="width:28%;color:{TEXT2}">{esc(d)}</td></tr>' for a, b, c, d in rows)
    return (f'<div class="ui"><table class="kt"><thead><tr><th>Fitur</th><th>Keterangan</th><th>Nilai di data latih</th>'
            f'</tr></thead><tbody>{trs}</tbody></table></div>')


def dropped_list(items):
    tone = {"leak": "p-coral", "": "p-soft"}
    return '<div class="ui">' + "".join(
        f'<div class="drop"><span class="pill {tone[t]}"><span class="code">{esc(c)}</span></span>'
        f'<p class="ts" style="margin-top:8px">{esc(d)}</p></div>' for c, d, t in items) + "</div>"
