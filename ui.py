"""Komponen tampilan (HTML + CSS) untuk aplikasi Streamlit Prediksi Retur.

Gaya: editorial industrial. Latar putih, panel abu-abu bersudut tegas dengan satu sudut terpotong,
judul huruf kapital lebar, label monospace, dan aksen biru elektrik.
Semua fungsi di sini hanya menghasilkan string HTML, tanpa memanggil Streamlit.
"""
import html
import re

import numpy as np

# ------------------------------------------------------------------ token desain
INK = "#1A1A1A"
TEXT2 = "#5C5C5C"      # teks sekunder, kontras 6,7:1 di atas putih
TEXT3 = "#8A8A8A"      # label kecil di atas abu-abu muda hanya untuk teks dekoratif
PANEL = "#F2F2F2"
LINE = "#E2E2E2"
DARK = "#1E1E1E"
DARK2 = "#333333"
BLUE = "#2B4EFF"
BLUE_SOFT = "#8FA2FF"
GREEN = "#22B35E"
RED = "#E5484D"
AMBER = "#D99A00"
WM = "#E8EAF5"

FONT_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@125,700;125,800"
    "&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');\n"
    "@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Sharp:opsz,wght,FILL,GRAD@20..48,300..500,0..1,0&display=swap');\n"
)

COMPONENT_CSS = """
:root { --ink:#1A1A1A; --t2:#5C5C5C; --t3:#8A8A8A; --panel:#F2F2F2; --line:#E2E2E2; --dark:#1E1E1E;
        --dark2:#333333; --blue:#2B4EFF; --blue-soft:#8FA2FF; --green:#22B35E; --red:#E5484D; --amber:#D99A00;
        --cut:14px; --pad:24px; }
.ui, .ui * { box-sizing:border-box; }
.ui { font-family:'Inter', sans-serif; color:var(--ink); font-size:15px; line-height:1.5; }
.ms { font-family:'Material Symbols Sharp'; font-weight:400; font-style:normal; font-size:18px; line-height:1;
      display:inline-block; vertical-align:middle; white-space:nowrap; -webkit-font-smoothing:antialiased; }

/* --- tipografi --- */
.dsp { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; text-transform:uppercase;
       letter-spacing:-0.01em; line-height:0.98; margin:0; color:var(--ink); }
.dsp mark { background:var(--blue); color:#fff; padding:0 .07em; -webkit-box-decoration-break:clone; box-decoration-break:clone; }
.h1 { font-size:clamp(36px, 4.5vw, 68px); }
.h2 { font-size:clamp(30px, 3.9vw, 58px); }
.h3 { font-size:clamp(22px, 2.2vw, 30px); }
.h4 { font-size:18px; font-weight:700; letter-spacing:0; }
.mono { font-family:'JetBrains Mono', monospace; font-size:11px; text-transform:uppercase; letter-spacing:.06em;
        color:var(--t2); font-weight:400; }
.mono.blue { color:var(--blue); }
.mono.ink { color:var(--ink); }
.lead { text-align:justify; hyphens:none; border-left:2px solid var(--line); padding:2px 0 2px 14px; color:var(--t2); font-size:16px; line-height:1.55;
        max-width:520px; margin:0; }
.body { color:var(--t2); font-size:14px; line-height:1.55; margin:0; }
.dot { display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--green); margin-right:7px;
       vertical-align:1px; }
.dot.blue { background:var(--blue); }

/* --- bentuk --- */
.cut { clip-path:polygon(0 0, 100% 0, 100% calc(100% - var(--cut)), calc(100% - var(--cut)) 100%, 0 100%); }
.panel { background:var(--panel); }
.btn { display:inline-block; background:var(--blue); color:#fff !important; text-decoration:none !important;
       font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; text-transform:uppercase; font-size:16px;
       padding:15px 22px; line-height:1.1; }
.btn:hover { background:#1E3BE0; }
.btn.block { display:block; }
.btn-line { display:inline-block; border:1px solid var(--ink); color:var(--ink) !important; text-decoration:none !important;
            font-family:'JetBrains Mono', monospace; font-size:12px; text-transform:uppercase; letter-spacing:.06em;
            padding:11px 14px; line-height:1; background:#fff; }
.btn-line:hover { background:var(--ink); color:#fff !important; }
.btn-line.off, .btn-line.off:hover { border-color:var(--line); color:#ABABAB !important; background:#fff; cursor:not-allowed; }
.mono.off { color:#ABABAB !important; cursor:not-allowed; }
.btn:focus-visible, .btn-line:focus-visible { outline:2px solid var(--blue); outline-offset:3px; }
.tag { display:inline-block; font-family:'JetBrains Mono', monospace; font-size:11px; text-transform:uppercase;
       letter-spacing:.06em; padding:6px 9px; line-height:1; white-space:nowrap; }
.tag.blue { background:var(--blue); color:#fff; }
.tag.ink { background:var(--ink); color:#fff; }
.tag.line { border:1px solid var(--line); color:var(--t2); }
.tag.red { background:#FCE7E7; color:#B42318; }
.tag.amber { background:#FBF0D2; color:#7A5600; }
.tag.green { background:#DDF3E6; color:#146C3A; }
.hatch { background:repeating-linear-gradient(135deg, #E6E6E6 0 1px, transparent 1px 11px), #EDEDED; }

/* --- bar atas: brand --- */
.brand { display:flex; align-items:center; gap:10px; }
.brand .lg { width:22px; height:22px; background:var(--blue); border-bottom-left-radius:8px; flex:none; }
.brand .wm { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:17px; letter-spacing:.01em;
             white-space:nowrap; text-transform:uppercase; }

/* --- rail bagian: nomor + judul di kiri, isi di kanan --- */
.sec { display:grid; grid-template-columns:minmax(0, 220px) minmax(0, 1fr); gap:24px; }
.rail { border-top:2px solid var(--ink); padding-top:20px; }
.rail .t { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:17px; text-transform:uppercase;
           margin-top:12px; }
.rail .s { margin-top:8px; }
.intro { padding:30px 32px 34px 32px; }
.intro .dsp { margin-top:24px; }
.intro .foot { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; margin-top:44px; }
.meta { border-left:2px solid #CFCFCF; padding-left:10px; line-height:1.7; }

/* --- hero dashboard --- */
.hero { display:grid; grid-template-columns:minmax(0, 1.05fr) minmax(0, 1fr); min-height:600px; }
.hero-l { padding:38px var(--pad) 32px var(--pad); display:flex; flex-direction:column; }
.hero-l .eb { border-bottom:1px solid var(--line); padding-bottom:14px; }
.hero-l .dsp { margin-top:34px; }
.hero-l .lead { margin-top:34px; }
.hero-l .cta { margin-top:auto; padding-top:36px; }
.hero-l .cta .mono { margin-bottom:12px; }
.hero-l .links { display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }
.bleed { margin:0 calc(-1 * var(--pad)); }
.fitbox { container-type:inline-size; }
.dsp.fit { font-size:calc((100vw - 2 * var(--pad)) * 0.512 * var(--fit)); font-size:calc(100cqw * var(--fit) * 0.995); line-height:1; }
.dsp.fit .ln { display:block; white-space:nowrap; }
.phead { display:grid; grid-template-columns:minmax(0, 1.05fr) minmax(0, 1fr); padding-top:38px; }
.phead .txt .eb, .hero-l .eb { border-bottom:1px solid var(--line); padding-bottom:14px; }
.phead .txt .dsp, .hero-l .dsp.fit { margin-top:34px; }
.phead .txt .lead { margin-top:34px; }
.phead .txt .lead, .hero-l .lead { max-width:none; }
.phead .side { display:flex; align-items:flex-end; justify-content:flex-end; padding-left:40px; }
.hero-r { background:var(--dark); color:#fff; display:flex; flex-direction:column; position:relative; min-height:100%; }
.hero-r .grid-bg { position:absolute; inset:0; background-image:linear-gradient(#2A2A2A 1px, transparent 1px),
                   linear-gradient(90deg, #2A2A2A 1px, transparent 1px); background-size:48px 48px; opacity:.6; }
.ticket { position:relative; background:#fff; color:var(--ink); margin:28px; padding:16px 18px 14px 18px; width:min(380px, calc(100% - 56px)); }
.ticket .row { display:flex; justify-content:space-between; align-items:center; gap:10px; }
.ticket .rt { display:flex; align-items:center; gap:12px; margin:14px 0 12px 0; }
.ticket .rt .dsp { font-size:24px; }
.ticket .ln { flex:1; height:3px; background:#E2E2E2; position:relative; }
.ticket .ln i { position:absolute; left:0; top:0; bottom:0; background:var(--blue); }
.hero-r .mid { position:relative; padding:12px 28px 28px 28px; margin-top:auto; }
.hero-r .mid .dsp { color:#fff; font-size:clamp(34px, 4.4vw, 64px); }
.params { display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); border-top:1px solid #3A3A3A; margin-top:22px; }
.params > div { padding:12px 10px 0 0; }
.params .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:700; font-size:20px; color:#fff; margin-top:4px; }
.hero-r .bar { position:relative; background:#111; display:flex; align-items:center; gap:18px; padding:16px 28px; }
.hero-r .bar .dsp { color:#fff; font-size:18px; }

/* --- strip KPI gelap --- */
.kpis { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); background:var(--dark); gap:1px; }
.kpi { background:var(--dark); display:flex; justify-content:space-between; align-items:flex-end; gap:10px;
       padding:20px 22px; border-left:1px solid #3A3A3A; min-width:0; }
.kpi:first-child { border-left:none; }
.kpi .n { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:56px; line-height:.8; color:#3A3A3A; }
.kpi .r { text-align:right; min-width:0; }
.kpi .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:26px; color:#fff; line-height:1; }
.kpi .mono { color:#9A9A9A; margin-top:8px; }

/* --- baris model (gaya akordeon) --- */
.rows { margin-top:12px; }
.mrow { background:var(--panel); display:grid; grid-template-columns:minmax(0, 1.25fr) minmax(0, 2.2fr) minmax(0, .9fr);
        gap:24px; align-items:center; padding:22px 24px; border-top:1px solid #fff; }
.mrow.best { background:#fff; outline:1px solid var(--line); outline-offset:-1px; }
.mrow .dsp { font-size:20px; }
.sc { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:16px; }
.sc .k { display:flex; justify-content:space-between; }
.sc .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:700; font-size:18px; margin-top:4px; }
.trk { height:4px; background:#DCDCDC; margin-top:8px; position:relative; }
.trk i { position:absolute; left:0; top:0; bottom:0; background:var(--ink); }
.mrow .m3 { text-align:right; }
.mrow .m3 .mono { display:block; margin-top:6px; }
.note { margin-top:14px; display:flex; gap:10px; align-items:flex-start; }

/* --- kartu hasil (3 kolom) --- */
.cards { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:16px; margin-top:12px; }
.card { background:var(--panel); border:1px solid #EAEAEA; padding:20px 20px 22px 20px; display:flex; flex-direction:column; min-width:0; }
.card .art { height:170px; margin-top:16px; display:flex; align-items:center; justify-content:center; }
.big { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:clamp(48px, 5vw, 76px);
       line-height:.9; letter-spacing:-0.02em; margin-top:28px; white-space:nowrap; }
.big small { font-size:.32em; margin-left:.25em; letter-spacing:0; }
.card .body { margin-top:12px; }
.cm { display:grid; grid-template-columns:58px 1fr 1fr; grid-template-rows:auto 1fr 1fr; gap:6px; margin-top:20px; flex:1 1 auto; min-height:0; }
.cm .h.row { align-self:center; }
.cm .h { font-family:'JetBrains Mono', monospace; font-size:10px; text-transform:uppercase; letter-spacing:.05em;
         color:var(--t2); padding:2px 0; }
.cm .c { background:var(--panel); padding:14px; display:flex; flex-direction:column; justify-content:flex-end; min-height:84px; }
.cm .c.on { background:var(--blue); color:#fff; }
.cm .c.on .mono { color:#DCE2FF; }
.cm .c .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:24px; line-height:1; }
.cm .c .mono { margin-top:6px; }

/* --- bagian gelap: faktor --- */
.darksec { background:var(--dark); color:#fff; padding:56px var(--pad) 48px var(--pad); }
.darksec .top { display:flex; justify-content:space-between; align-items:flex-end; gap:20px; flex-wrap:wrap;
                border-bottom:1px solid #3A3A3A; padding-bottom:26px; }
.darksec .dsp { color:#fff; }
.darksec .top > .dsp { flex:1 1 520px; }
.darksec .top > .mono { flex:0 1 auto; max-width:420px; text-align:right; line-height:1.7; }
.darksec .mono { color:#9A9A9A; }
.fxgrid { display:grid; grid-template-columns:minmax(0, 1.75fr) minmax(0, 1fr); gap:40px; margin-top:8px; }
.chart { min-width:0; }
.fr2 { display:grid; grid-template-columns:minmax(0, 300px) minmax(0, 1fr); gap:24px; align-items:center;
       padding:14px 0; border-bottom:1px solid #2C2C2C; }
.fr2:last-child { border-bottom:none; }
.fr2.axisrow { padding:18px 0 6px 0; border-bottom:none; }
.fr2 .axis { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); margin-right:64px; }
.fr2 .axis span { border-left:1px solid #3A3A3A; padding-left:6px; }
.fr2 .lab .dsp { font-size:16px; line-height:1.2; }
.fr2 .lab .dsp u { text-decoration:none; border-bottom:2px solid var(--blue); margin-right:10px; }
.fr2 .lab .s { color:#8A8A8A; margin-top:6px; text-transform:none; }
.trk2 { display:flex; align-items:center; gap:14px; min-width:0; }
.trk2 i { display:block; height:14px; background:#4A4A4A; flex:none; }
.trk2 i.on { background-color:var(--blue); background-image:repeating-linear-gradient(135deg, var(--blue) 0 6px, #5571FF 6px 9px); }
.trk2 .val { color:#BDBDBD; width:50px; flex:none; }
.insight { background:#262626; padding:26px 26px 28px 26px; align-self:start; }
.insight .reco { margin-top:28px; }

.insight .dsp { color:#fff; }
.insight .ist { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); border-top:1px solid #3A3A3A; margin-top:24px; }
.insight .ist > div { padding:16px 12px 0 0; }
.grs { margin-top:10px; }
.gr { padding:9px 0; }
.gk { display:flex; justify-content:space-between; gap:10px; font-size:13.5px; color:#DADADA; }
.gt { height:6px; background:#333; margin-top:7px; }
.gt i { display:block; height:100%; background:#6A6A6A; }
.insight .ist .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:44px; line-height:1; color:#fff; }
.insight .ist .v small { font-size:.4em; margin-left:.15em; }
.insight .ist .mono { margin-top:8px; }
.reco.dk { color:#DADADA; }

/* --- form dan hasil prediksi --- */
.res { background:var(--panel); padding:22px 22px 24px 22px; }
.res .top { display:flex; justify-content:space-between; align-items:center; gap:10px; }
.res .big { margin-top:22px; }
.gauge { height:10px; background:#DCDCDC; position:relative; margin-top:22px; }
.gauge i { position:absolute; left:0; top:0; bottom:0; }
.gauge b { position:absolute; top:-6px; bottom:-6px; width:2px; background:var(--ink); }
.gscale { display:flex; justify-content:space-between; margin-top:8px; }
.kv { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); border-top:1px solid var(--line); margin-top:20px; }
.kv > div { padding:12px 10px 0 0; }
.kv .v { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:700; font-size:20px; margin-top:4px; }
.reco { border-left:2px solid var(--blue); padding:2px 0 2px 12px; margin-top:20px; font-size:14px; line-height:1.55; }
.fx { margin-top:22px; border-top:1px solid var(--line); padding-top:16px; }
.fxr { display:grid; grid-template-columns:minmax(0,1fr) 54px; gap:4px 12px; padding:10px 0; border-bottom:1px solid var(--line); }
.fxr:last-child { border-bottom:none; }
.fxr .n { font-size:14px; font-weight:500; }
.fxr .v { text-align:right; font-family:'JetBrains Mono', monospace; font-size:13px; }
.fxr .s { grid-column:1 / 3; }
.fxr .trk { grid-column:1 / 3; margin-top:2px; height:3px; }
.empty { border:1px dashed #CFCFCF; padding:28px 20px; text-align:center; margin-top:18px; }
.empty .dsp { font-size:20px; margin-top:10px; }
.grp { display:flex; justify-content:space-between; align-items:center; gap:10px; border-top:2px solid var(--ink);
       padding-top:14px; }
.grp .dsp { font-size:17px; }
.steps { margin-top:8px; }
.step { display:grid; grid-template-columns:44px minmax(0,1fr); gap:10px; padding:14px 0; border-bottom:1px solid var(--line); }
.step:last-child { border-bottom:none; }
.step .n { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:20px; }
.step .n u { text-decoration:none; border-bottom:2px solid var(--blue); }
.step .a { font-weight:500; font-size:15px; }

/* --- kamus --- */
.krow { background:var(--panel); display:grid; grid-template-columns:minmax(0, 1.1fr) minmax(0, 1.6fr) minmax(0, 1fr);
        gap:24px; padding:18px 22px; border-top:1px solid #fff; align-items:start; }
.krow .dsp { font-size:15px; line-height:1.2; }
.krow .mono { margin-top:6px; }
.krow .r { text-align:right; }
.krow .r .mono { margin-top:0; text-transform:none; letter-spacing:0; font-size:12px; line-height:1.5; }

/* --- footer --- */
.sfoot { display:flex; justify-content:space-between; align-items:center; gap:20px; flex-wrap:wrap;
         border-top:1px solid var(--line); padding-top:22px; }
.sfoot .l { display:flex; align-items:center; gap:14px; }
.sfoot .lg { width:22px; height:22px; background:var(--blue); border-bottom-left-radius:8px; flex:none; }
.sfoot .r { display:flex; gap:22px; flex-wrap:nowrap; flex:none; }
.sfoot .r a, .sfoot .r span, .sfoot .l .mono { white-space:nowrap; }
.sfoot a { text-decoration:none !important; }
.sfoot a:hover { color:var(--blue) !important; }
.foot4 { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:24px; border-top:1px solid var(--line); padding-top:22px; }
.foot4 .mono.ink { line-height:2.1; }
.foot4 a { color:var(--ink) !important; text-decoration:none !important; }
.foot4 a:hover { color:var(--blue) !important; }
.foot4 .dsp { font-size:18px; margin:10px 0 6px 0; }
.wordmark { font-family:'Archivo', sans-serif; font-stretch:125%; font-weight:800; font-size:20.5vw; line-height:.8;
            color:#E8EAF5; letter-spacing:-0.02em; margin:46px 0 20px 0; white-space:nowrap; overflow:hidden; text-align:center; }
.legal { display:flex; justify-content:space-between; gap:16px; flex-wrap:wrap; border-top:1px solid var(--line); padding-top:14px; }

/* --- utilitas --- */
.mt8 { margin-top:8px; } .mt12 { margin-top:12px; } .mt16 { margin-top:16px; } .mt24 { margin-top:24px; }
.mt40 { margin-top:40px; } .mt64 { margin-top:64px; }
.mob { display:none; }
"""

DASH_CSS = """
/* --- Dashboard sebagai landing page: ruang lebih lega, hanya berlaku di dalam .dash --- */
.dash > .s-top { margin-top:-16px; }
.dash .hero-l .hm { margin:auto 0; padding:48px 0 8px 0; }
.dash .hero-r .mid { margin-top:auto; }
.dash .hero-l { padding:64px var(--pad) 48px var(--pad); }
.dash .hero-l .dsp.fit { margin-top:0; }
.dash .hero-l .lead { margin-top:44px; font-size:18px; }
.dash .hero-l .cta { padding-top:56px; }
.dash .hero-l .cta .mono { margin-bottom:16px; }
.dash .hero-l .links { margin-top:16px; }
.dash .ticket { margin:48px; width:min(420px, calc(100% - 96px)); padding:20px 22px 18px 22px; }
.dash .hero-r .mid { padding:16px 48px 48px 48px; }
.dash .params { margin-top:32px; }
.dash .params > div { padding-top:16px; }
.dash .hero-r .bar { padding:24px 48px; }
.dash .kpi { padding:36px 32px; }
.dash .kpi .n { font-size:84px; }
.dash .kpi .v { font-size:34px; }
.dash .kpi .mono { margin-top:12px; }
.dash .sec { gap:40px; grid-template-columns:minmax(0, 260px) minmax(0, 1fr); }
.dash .rail { padding-top:24px; }
.dash .intro { padding:48px 48px 52px 48px; }
.dash .intro .dsp { margin-top:36px; }
.dash .intro .foot { margin-top:56px; }
.dash .rows { margin-top:16px; }
.dash .mrow { padding:36px 36px; gap:40px; border-top:2px solid #fff; }
.dash .mrow .dsp { font-size:24px; }
.dash .mrow .body { margin-top:12px; }
.dash .sc { gap:28px; }
.dash .sc .v { font-size:22px; margin-top:6px; }
.dash .trk { height:5px; margin-top:12px; }
.dash .note { margin-top:24px; }
.dash .cards { gap:16px; margin-top:16px; }
.dash .card { padding:32px 32px 36px 32px; }
.dash .card .art { height:240px; margin-top:24px; }
.dash .big { margin-top:44px; }
.dash .card .body { margin-top:16px; }
.dash .cm { margin-top:32px; gap:8px; }
.dash .cm .c { padding:20px; min-height:110px; }
.dash .darksec { padding:112px var(--pad) 104px var(--pad); }
.dash .darksec .top { padding-bottom:40px; }
.dash .fxgrid { margin-top:24px; gap:64px; }
.dash .fr2 { padding:22px 0; }
.dash .insight { padding:40px 40px 44px 40px; }
"""
DASH_TAB = """
  .dash .scr { min-height:0; padding:64px 0; }
  .dash .scr.s-top, .dash .scr.s-dark { padding:0; }
  .dash .s-top .hero { min-height:0; }
  .dash .hero { min-height:0; }
  .dash .hero-r .mid { padding:16px 32px 36px 32px; }
  .dash .hero-r .bar { padding:20px 32px; }
  .dash .ticket { margin:32px; width:min(420px, calc(100% - 64px)); }
  .dash .sec { grid-template-columns:minmax(0,1fr); gap:20px; }
  .dash .intro { padding:40px 36px 44px 36px; }
  .dash .intro .foot { margin-top:56px; }
  .dash .mrow { padding:28px; gap:20px; }
  .dash .darksec { padding:88px var(--pad) 80px var(--pad); }
  .dash .fxgrid { gap:36px; }
"""
DASH_MOB = """
  .dash .scr { padding:44px 0; }
  .dash .scr.s-top, .dash .scr.s-dark { padding:0; }
  .dash .hero-l { padding:36px var(--pad) 32px var(--pad); }
  .dash .hero-l .hm { padding:32px 0 0 0; }
  .dash .hero-l .lead { margin-top:28px; font-size:16px; }
  .dash .hero-l .cta { padding-top:36px; }
  .dash .ticket { margin:var(--pad); width:calc(100% - 2 * var(--pad)); }
  .dash .hero-r .mid { padding:12px var(--pad) 28px var(--pad); }
  .dash .hero-r .bar { padding:16px var(--pad); }
  .dash .kpi { padding:22px var(--pad); }
  .dash .kpi .n { font-size:48px; }
  .dash .kpi .v { font-size:24px; }
  .dash .intro { padding:28px 20px 30px 20px; }
  .dash .intro .foot { margin-top:36px; }
  .dash .mrow { padding:22px 20px; }
  .dash .mrow .dsp { font-size:20px; }
  .dash .sc { gap:12px; }
  .dash .card { padding:24px 20px 26px 20px; }
  .dash .card .art { height:180px; }
  .dash .big { margin-top:28px; }
  .dash .darksec { padding:64px var(--pad) 56px var(--pad); }
  .dash .insight { padding:24px 20px; }
"""

MOTION_CSS = """
/* --- Dashboard: tiap bagian setinggi satu layar --- */
.dash .scr { min-height:calc(100vh - 72px); display:flex; flex-direction:column; justify-content:center; padding:56px 0; }
.dash .scr.s-top { padding:0; justify-content:flex-start; }
.dash .s-top .hero { flex:1 1 auto; min-height:520px; }
.dash .scr.s-dark { padding:0; }
.dash .s-dark .darksec { flex:1 1 auto; display:flex; flex-direction:column; justify-content:center; }
.dash .sgap { height:24px; }

/* --- transisi halus --- */
.dash .btn, .dash .btn-line, .dash .mrow, .dash .card, .sfoot a { transition:background-color .3s ease, color .3s ease,
  border-color .3s ease, translate .35s cubic-bezier(.2,.7,.2,1), box-shadow .35s ease; }
.dash .mrow:hover { background:#fff; }
.dash .mrow.best:hover { background:#FAFBFF; }
.dash .card:hover { translate:0 -4px; box-shadow:0 18px 36px rgba(26,26,26,.07); }
.dash .btn:hover { translate:0 -1px; }
html { scroll-behavior:smooth; }

@media (prefers-reduced-motion: no-preference) {
  /* hero: muncul berurutan saat halaman dibuka */
  @keyframes rt-up { from { opacity:0; transform:translateY(28px); } to { opacity:1; transform:none; } }
  @keyframes rt-left { from { opacity:0; transform:translateX(40px); } to { opacity:1; transform:none; } }
  @keyframes rt-fade { from { opacity:0; } to { opacity:1; } }
  @keyframes rt-grow { from { transform:scaleX(0); } to { transform:scaleX(1); } }
  .dash .hero-l .eb { animation:rt-up .7s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-l .hm .ln { animation:rt-up .8s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-l .hm .ln:nth-child(1) { animation-delay:.08s; }
  .dash .hero-l .hm .ln:nth-child(2) { animation-delay:.18s; }
  .dash .hero-l .hm .ln:nth-child(3) { animation-delay:.28s; }
  .dash .hero-l .lead { animation:rt-up .8s .4s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-l .cta { animation:rt-up .8s .52s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-r .grid-bg { animation:rt-fade 1.2s ease both; }
  .dash .ticket { animation:rt-left .9s .3s cubic-bezier(.2,.7,.2,1) both; }
  .dash .ticket .ln i { transform-origin:left; animation:rt-grow 1.1s .9s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-r .mid { animation:rt-up .9s .45s cubic-bezier(.2,.7,.2,1) both; }
  .dash .hero-r .bar { animation:rt-fade .9s .7s ease both; }
  .dash .kpi { animation:rt-up .8s cubic-bezier(.2,.7,.2,1) both; animation-delay:calc(.6s + var(--i, 0) * .08s); }
}

/* bagian di bawah hero: muncul mengikuti scroll (browser yang mendukung scroll-driven animation) */
@supports (animation-timeline: view()) {
  @media (prefers-reduced-motion: no-preference) {
    @keyframes rv-in { from { opacity:0; transform:translateY(56px); } to { opacity:1; transform:none; } }
    @keyframes rv-bar { from { transform:scaleX(0); } to { transform:scaleX(1); } }
    .dash .scr:not(.s-top) .rv { animation:rv-in linear both; animation-timeline:view();
      animation-range:entry calc(var(--i, 0) * 6%) cover calc(28% + var(--i, 0) * 6%); }
    .dash .scr:not(.s-top) .trk i, .dash .trk2 i, .dash .gt i { transform-origin:left; animation:rv-bar linear both;
      animation-timeline:view(); animation-range:entry 20% cover 45%; }
  }
}
"""

WIDE_CSS = """
/* --- layar lebar (monitor besar): huruf ikut membesar agar tetap terbaca dan proporsional --- */
@media (min-width: 1800px) {
  .ui { font-size:16px; }
  .mono, .tag, .cm .h { font-size:12.5px; }
  .body { font-size:15.5px; }
  .lead { font-size:20px; }
  .dash .hero-l .lead { font-size:21px; }
  .h2 { font-size:clamp(30px, 3.3vw, 84px); }
  .h3 { font-size:clamp(22px, 1.9vw, 40px); }
  .big { font-size:clamp(48px, 4.6vw, 112px); }
  .dash .ticket { width:min(500px, calc(100% - 96px)); }
  .dash .ticket .rt .dsp { font-size:30px; }
  .hero-r .mid .dsp { font-size:clamp(34px, 4.2vw, 104px); }
  .params .v { font-size:26px; }
  .hero-r .bar .dsp { font-size:22px; }
  .dash .kpi { padding:44px 36px; }
  .dash .kpi .n { font-size:110px; }
  .dash .kpi .v { font-size:44px; }
  .dash .sec { grid-template-columns:minmax(0, 320px) minmax(0, 1fr); gap:48px; }
  .rail .t { font-size:20px; }
  .dash .intro { padding:56px 56px 60px 56px; }
  .dash .mrow { padding:44px 44px; }
  .dash .mrow .dsp { font-size:28px; }
  .dash .sc .v { font-size:26px; }
  .dash .card { padding:40px; }
  .dash .card .art { height:320px; }
  .dash .card .art svg { width:200px; height:200px; }
  .cm .c .v { font-size:32px; }
  .dash .cm .c { min-height:140px; padding:24px; }
  .fr2 { grid-template-columns:minmax(0, 380px) minmax(0, 1fr); }
  .fr2 .lab .dsp { font-size:19px; }
  .trk2 i { height:18px; }
  .insight { padding:48px; }
  .insight .ist .v { font-size:60px; }
  .sfoot .dsp.h4 { font-size:20px; }
  .btn { font-size:19px; padding:18px 26px; }
  .btn-line { font-size:13px; padding:13px 16px; }
}
"""

TABLET_RULES = """
  .hero { grid-template-columns:minmax(0,1fr); min-height:0; }
  .phead { grid-template-columns:minmax(0,1fr); }
  .phead .side { justify-content:flex-start; padding:24px 0 0 0; }
  .dsp.fit { font-size:calc((100vw - 2 * var(--pad)) * var(--fit)); font-size:calc(100cqw * var(--fit) * 0.995); }
  .hero-r { min-height:0; }
  .hero-r .mid { margin-top:8px; }
  .kpis { grid-template-columns:repeat(2, minmax(0,1fr)); }
  .kpi:nth-child(3) { border-left:none; }
  .sec { grid-template-columns:minmax(0,1fr); gap:16px; }
  .cards { grid-template-columns:minmax(0,1fr) minmax(0,1fr); }
  .cards .card:nth-child(2) { grid-column:1 / 3; grid-row:2; }
  .mrow { grid-template-columns:minmax(0,1fr); gap:14px; }
  .mrow .m3 { text-align:left; }
  .fxgrid { grid-template-columns:minmax(0,1fr); gap:28px; }
  .fr2 { grid-template-columns:minmax(0, 230px) minmax(0,1fr); }
  .foot4 { grid-template-columns:repeat(2, minmax(0,1fr)); }
  .krow { grid-template-columns:minmax(0,1fr) minmax(0,1.4fr); }
  .krow .r { grid-column:1 / 3; text-align:left; }
"""
MOBILE_RULES = """
  .ui { font-size:14px; }
  .ui, :root { --pad:14px; }
  .dash .dsp.fit, .cta-t .dsp.fit { font-size:clamp(30px, 9vw, 40px) !important; line-height:1.02; }
  .dash .dsp.fit .ln, .cta-t .dsp.fit .ln { display:inline; white-space:normal; }
  .darksec .top > .mono { text-align:left; max-width:none; }
  .lead { text-align:left; }
  .hero-l { padding:26px var(--pad) 22px var(--pad); }
  .phead { padding-top:26px; }
  .phead .txt .dsp, .phead .txt .lead, .hero-l .dsp, .hero-l .lead { margin-top:24px; }
  .hero-r .mid { padding:8px 18px 22px 18px; }
  .ticket { margin:18px; width:calc(100% - 36px); }
  .params { grid-template-columns:repeat(3, minmax(0,1fr)); row-gap:12px; }
  .hero-r .bar { padding:14px 18px; }
  .kpis { grid-template-columns:minmax(0,1fr); }
  .kpi { padding:16px 18px; border-left:none; border-top:1px solid #3A3A3A; }
  .kpi:first-child { border-top:none; }
  .kpi .n { font-size:38px; }
  .kpi .v { font-size:20px; }
  .intro { padding:22px 18px 24px 18px; }
  .intro .foot { margin-top:28px; }
  .cards { grid-template-columns:minmax(0,1fr); }
  .cards .card:nth-child(2) { grid-column:auto; grid-row:auto; }
  .mrow { padding:18px; }
  .sc { gap:10px; }
  .darksec { padding:36px var(--pad) 28px var(--pad); }
  .fr2 { grid-template-columns:minmax(0,1fr); gap:10px; }
  .fr2.axisrow { display:none; }
  .insight { padding:20px 18px; }
  .insight .ist .v { font-size:34px; }
  .krow { grid-template-columns:minmax(0,1fr); gap:8px; padding:16px 18px; }
  .krow .r { grid-column:auto; }
  .foot4 { grid-template-columns:minmax(0,1fr); gap:18px; }
  .sfoot { flex-direction:column; align-items:flex-start; }
  .sfoot .l .mono { white-space:normal; }
  .sfoot .r { gap:10px 18px; flex:initial; flex-wrap:wrap; }
  .mob { display:block; }
"""
COMPONENT_CSS += DASH_CSS
COMPONENT_CSS += MOTION_CSS
COMPONENT_CSS += WIDE_CSS
COMPONENT_CSS += ("@media (max-width: 1180px) {" + TABLET_RULES + DASH_TAB + "}\n"
                  "@media (max-width: 680px) {" + MOBILE_RULES + DASH_MOB + "}\n")


# ------------------------------------------------------------------ util
def icon(name, size=None):
    st_ = f' style="font-size:{size}px"' if size else ""
    return f'<span class="ms" aria-hidden="true"{st_}>{name}</span>'


def esc(x):
    return html.escape(str(x))


def hl(text):
    """Teks judul: bagian di antara *bintang* diberi sorotan biru."""
    return re.sub(r"\*(.+?)\*", r"<mark>\1</mark>", esc(text))


def pct(v, digits=1):
    return f"{v * 100:.{digits}f}"


# ------------------------------------------------------------------ judul selebar garis
# Lebar huruf Archivo Expanded ExtraBold (satuan em), untuk menghitung ukuran judul agar baris
# terpanjangnya pas sepanjang garis label di atasnya.
ADVANCE = {'A': 0.933, 'B': 0.914, 'C': 0.942, 'D': 0.933, 'E': 0.863, 'F': 0.799, 'G': 1.012, 'H': 0.989, 'I': 0.373, 'J': 0.734, 'K': 0.951, 'L': 0.754, 'M': 1.148, 'N': 0.988, 'O': 1.013, 'P': 0.861, 'Q': 1.013, 'R': 0.932, 'S': 0.867, 'T': 0.848, 'U': 0.968, 'V': 0.904, 'W': 1.213, 'X': 0.94, 'Y': 0.918, 'Z': 0.857, '0': 0.786, '1': 0.703, '2': 0.783, '3': 0.789, '4': 0.781, '5': 0.789, '6': 0.791, '7': 0.726, '8': 0.803, '9': 0.791, ' ': 0.304, '.': 0.349, ',': 0.349, '-': 0.416, '?': 0.715, '!': 0.358, '&': 1.001, '%': 1.132, '(': 0.371, ')': 0.371, '/': 0.308, ':': 0.344, '+': 0.736}


def line_em(text):
    t = text.replace("*", "").upper()
    marks = text.count("*") // 2
    return sum(ADVANCE.get(c, 0.8) for c in t) - 0.01 * len(t) + 0.14 * marks


def fit_title(lines, level=1):
    """Judul besar yang ukurannya mengikuti lebar kolom: baris terpanjang = selebar kolom."""
    fit = 1 / max(line_em(x) for x in lines)
    body = " ".join(f'<span class="ln">{hl(x)}</span>' for x in lines)
    return (f'<div class="dsp fit" role="heading" aria-level="{level}" style="--fit:{fit:.5f}">{body}</div>')


# ------------------------------------------------------------------ kerangka
def link_html(text, url, cls):
    """Tautan keluar. Tanpa URL, tautan tampil nonaktif (misalnya video yang belum diunggah)."""
    if not url:
        return (f'<span class="{cls} off" aria-disabled="true" title="Belum tersedia">{esc(text)} · segera</span>')
    return f'<a class="{cls}" href="{url}" target="_blank" rel="noopener">{esc(text)} ↗</a>'


def brand(name):
    return f'<div class="ui brand"><span class="lg" aria-hidden="true"></span><span class="wm">{esc(name)}</span></div>'


def intro(num, rail_title, rail_sub, eyebrow, title, lead=None, meta_lines=None, right_note=None):
    """Bagian pembuka halaman: rail kiri (nomor + judul) dan panel abu-abu berisi judul besar."""
    lead_html = f'<p class="lead mt24">{esc(lead)}</p>' if lead else ""
    foot = ""
    if meta_lines or right_note:
        ml = "".join(f"<div>{esc(x)}</div>" for x in (meta_lines or []))
        rn = f'<div class="mono">{esc(right_note)}</div>' if right_note else ""
        foot = f'<div class="foot"><div class="mono meta">{ml}</div>{rn}</div>'
    sub = f'<div class="mono s">{esc(rail_sub)}</div>' if rail_sub else ""
    return f"""<div class="ui sec"><div class="rail rv"><div class="mono blue">{esc(num)} /</div>
      <div class="t">{esc(rail_title)}</div>{sub}</div>
      <div class="panel cut intro rv"><div class="mono">[ {esc(eyebrow)} ]</div>
      <div class="dsp h2" role="heading" aria-level="2">{hl(title)}</div>{lead_html}{foot}</div></div>"""


def page_head(eyebrow, lines, lead, meta_lines):
    """Pembuka halaman: pola sama dengan hero Dashboard (label, judul besar, deskripsi)."""
    ml = "".join(f"<div>{esc(x)}</div>" for x in meta_lines)
    return f"""<div class="ui phead"><div class="txt fitbox"><div class="mono eb">{esc(eyebrow)}</div>
      {fit_title(lines)}<p class="lead">{esc(lead)}</p></div>
      <div class="side"><div class="mono meta">{ml}</div></div></div>"""


def cta_text():
    """Penutup Dashboard ala landing page: ajakan mencoba prediksi."""
    return f"""<div class="ui fitbox cta-t"><div class="mono eb" style="border-bottom:1px solid #D6D6D6;padding-bottom:14px">
      [ Punya pesanan yang meragukan? ]</div><div style="height:36px"></div>
      {fit_title(["Cek peluang", "*returnya sekarang*."], level=2)}
      <p class="lead" style="margin-top:32px;max-width:none">Isi data satu pesanan atau unggah file CSV berisi banyak pesanan.
      Model langsung menghitung peluang retur beserta faktor penyebabnya.</p></div>"""


def side_intro(eyebrow, title, lead):
    """Judul untuk kolom kiri halaman yang berisi form (gaya bagian kontak referensi)."""
    return f"""<div class="ui"><div class="mono">[ {esc(eyebrow)} ]</div>
      <div class="dsp h2 mt24" role="heading" aria-level="1">{hl(title)}</div><p class="lead mt24">{esc(lead)}</p></div>"""


def group_head(num, title, tag=None):
    t = f'<span class="tag blue">{esc(tag)}</span>' if tag else ""
    return (f'<div class="ui grp"><div><span class="mono blue">{esc(num)} /</span> '
            f'<span class="dsp h4" style="margin-left:6px">{esc(title)}</span></div>{t}</div>')


def mono(text, cls=""):
    return f'<div class="ui"><div class="mono {cls}">{esc(text)}</div></div>'


# ------------------------------------------------------------------ dashboard
def dashboard(meta, comp, imp, labels, links, groups=None):
    m = meta["metrics"]
    best, best_sc = meta["model_name"], meta["scenario"]
    short = {"1. Direct": "Direct", "2. Preprocessing": "Preprocessing", "3. Tuning": "Tuning"}
    rf = comp[comp["Model"] == best].set_index("Skenario")["F1-score"]
    cm = np.array(meta["confusion_matrix"])
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    colab = links[0][2]

    # --- hero
    link_btns = "".join(link_html(t, u, "btn-line") for _, t, u in links[1:])
    params = meta["best_params"]
    plabel = {"n_estimators": "Pohon", "max_depth": "Kedalaman", "max_features": "Fitur/split",
              "min_samples_split": "Min. split", "min_samples_leaf": "Min. daun"}
    pcells = "".join(f'<div><div class="mono">{plabel.get(k, k)}</div><div class="v">{v:g}</div></div>'
                     for k, v in sorted(params.items(), key=lambda kv: list(plabel).index(kv[0])
                                        if kv[0] in plabel else 9))
    gain = rf[best_sc] - rf["2. Preprocessing"]
    hero = f"""<div class="ui hero">
      <div class="hero-l fitbox">
        <div class="mono eb">01 / Dashboard · Capstone BK Data Science · BK-DS-07</div>
        <div class="hm">{fit_title(["Tahu pesanan mana", "yang *akan diretur*,", "sebelum terjadi."])}
        <p class="lead">Model machine learning yang memperkirakan peluang sebuah pesanan e-commerce diajukan retur,
        dilatih dari 25.000 data pesanan.</p></div>
        <div class="cta"><div class="mono">Langkah pertama · lihat cara modelnya dibuat</div>
          <a class="btn cut block" href="{colab}" target="_blank" rel="noopener">› Buka notebook Colab</a>
          <div class="links">{link_btns}</div></div>
      </div>
      <div class="hero-r"><div class="grid-bg"></div>
        <div class="ticket"><div class="row"><span class="mono ink">RF-TUNING-2026</span>
          <span class="mono blue"><span class="dot blue"></span>Aktif</span></div>
          <div class="rt"><span class="dsp">{rf['2. Preprocessing']:.3f}</span><span class="ln"><i style="width:62%"></i></span>
          <span class="dsp">{rf[best_sc]:.3f}</span></div>
          <div class="row"><span class="mono">F1 sebelum tuning</span><span class="mono">sesudah tuning</span></div></div>
        <div class="mid"><div class="mono" style="color:#9A9A9A">Model terpilih</div>
          <div class="dsp mt8">{esc(best)}</div>
          <div class="params">{pcells}</div></div>
        <div class="bar"><span class="mono" style="color:#9A9A9A">F1 naik</span>
          <span class="dsp">+{gain * 100:.1f} poin</span><span class="mono" style="color:#9A9A9A;margin-left:auto">
          RandomizedSearchCV · Stratified 5-fold</span></div>
      </div></div>"""

    # --- strip KPI
    kp = [("F1-score", m["F1-score"], "Metrik utama"), ("Precision", m["Precision"], "Prediksi retur yang benar"),
          ("Recall", m["Recall"], "Retur yang dikenali"), ("Accuracy", m["Accuracy"], f"{meta['n_test']:,} data uji")]
    kpis = "".join(f'<div class="kpi rv" style="--i:{i - 1}"><span class="n">{i:02d}</span><div class="r"><div class="v">{pct(v)}%</div>'
                   f'<div class="mono">{esc(a)} · {esc(b)}</div></div></div>' for i, (a, v, b) in enumerate(kp, 1))
    kpis = f'<div class="ui kpis">{kpis}</div>'

    # --- 01 perbandingan model
    sec1 = intro("01", "Perbandingan", "9 model", "Model mana yang paling baik?",
                 f"*{best}*. Terbaik dari 9 model.",
                 meta_lines=["3 algoritma × 3 skenario", "diukur pada data uji yang sama"],
                 right_note="Dipilih dari F1-score, bukan accuracy.")
    rows = []
    desc = {"Logistic Regression": "Model linear, cepat dan mudah dijelaskan.",
            "Random Forest": "Gabungan banyak decision tree (bagging).",
            "Voting (LR+KNN+DT)": "Voting soft dari LR, KNN, dan Decision Tree."}
    for i, mdl in enumerate(["Logistic Regression", "Random Forest", "Voting (LR+KNN+DT)"], 1):
        sub = comp[comp["Model"] == mdl].set_index("Skenario")
        is_best = mdl == best
        cells = []
        for sc, lab in short.items():
            v = sub.loc[sc, "F1-score"]
            on = is_best and sc == best_sc
            col = "var(--blue)" if on else ("#BDBDBD" if sc == "1. Direct" else "var(--ink)")
            cells.append(f'<div><div class="k"><span class="mono">{lab}</span></div><div class="v">{v:.3f}</div>'
                         f'<div class="trk"><i style="width:{v * 100:.0f}%;background:{col}"></i></div></div>')
        t = sub.loc[best_sc]
        right = ('<span class="tag blue">Terpilih</span>' if is_best else '<span class="tag line">Pembanding</span>')
        rows.append(f"""<div class="mrow rv {'best' if is_best else ''}" style="--i:{i - 1}"><div><div class="dsp">{i:02d} {esc(mdl.split(' (')[0])}</div>
          <p class="body mt8">{esc(desc[mdl])}</p></div><div class="sc">{''.join(cells)}</div>
          <div class="m3">{right}<span class="mono">P {t['Precision']:.2f} · R {t['Recall']:.2f} · Acc {t['Accuracy']:.2f}</span></div></div>""")
    note = ('<div class="note"><span class="tag line">Catatan</span><p class="body">Skor Direct tampak tinggi karena masih '
            'memakai <b>return_reason</b> (data leakage: alasan retur baru ada setelah retur diajukan) dan data uji '
            'berisi duplikat data latih. Karena itu skenario Direct tidak dipakai.</p></div>')
    sec1 += f'<div class="ui rows">{"".join(rows)}</div><div class="ui rv" style="--i:3">{note}</div>'

    # --- 02 evaluasi: 3 kartu
    sec2 = intro("02", "Evaluasi", "Data uji", "Seberapa bisa diandalkan?",
                 "*Diukur*, bukan diklaim.",
                 meta_lines=[f"{meta['n_test']:,} pesanan data uji", f"CV F1 {meta['cv_f1']:.3f} · ambang {meta['threshold']:.0%}"],
                 right_note="Angka diambil dari data yang tidak dipakai saat latihan.")
    r = tp / (tp + fn)
    p = tp / (tp + fp)
    circ = 2 * np.pi * 34
    donut = (f'<svg width="150" height="150" viewBox="0 0 100 100" aria-hidden="true"><circle cx="50" cy="50" r="34" '
             f'fill="none" stroke="#D6D6D6" stroke-width="12"/><circle cx="50" cy="50" r="34" fill="none" stroke="{BLUE}" '
             f'stroke-width="12" stroke-dasharray="{circ * r:.1f} {circ:.1f}" transform="rotate(-90 50 50)"/></svg>')
    rings = ('<svg width="150" height="150" viewBox="0 0 100 100" aria-hidden="true">' +
             "".join(f'<circle cx="50" cy="50" r="{rr}" fill="none" stroke="{INK}" stroke-width="1" stroke-dasharray="2 2"/>'
                     for rr in (44, 34, 24)) + f'<circle cx="50" cy="50" r="12" fill="{BLUE}"/></svg>')
    c1 = f"""<div class="card rv" style="--i:0"><div class="mono">Recall · retur tertangkap</div><div class="art hatch">{donut}</div>
      <div class="big">{pct(r)}<small>%</small></div><p class="body">{tp:,} dari {tp + fn:,} pesanan retur dikenali model.</p></div>"""
    c2 = f"""<div class="card rv" style="background:#fff;--i:1"><div class="mono">Confusion matrix</div>
      <div class="dsp h3 mt16">{tp:,} retur tertangkap, {fn:,} terlewat.</div>
      <div class="cm"><span></span><span class="h">Prediksi tidak</span><span class="h">Prediksi retur</span>
        <span class="h row">Aktual tidak</span>
        <div class="c"><div class="v">{tn:,}</div><div class="mono">Benar tidak retur</div></div>
        <div class="c"><div class="v">{fp:,}</div><div class="mono">Alarm palsu</div></div>
        <span class="h row">Aktual retur</span>
        <div class="c"><div class="v">{fn:,}</div><div class="mono">Terlewat</div></div>
        <div class="c on"><div class="v">{tp:,}</div><div class="mono">Tertangkap</div></div></div></div>"""
    c3 = f"""<div class="card rv" style="--i:2"><div class="mono">Precision · tebakan yang tepat</div><div class="art hatch">{rings}</div>
      <div class="big">{pct(p)}<small>%</small></div><p class="body">Dari {tp + fp:,} pesanan yang ditandai retur, {tp:,} memang diretur.</p></div>"""
    sec2 += f'<div class="ui cards">{c1}{c2}{c3}</div>'

    # --- bagian gelap: faktor berpengaruh
    top = imp.head(6).reset_index(drop=True)
    vmax = float(np.ceil(top["penurunan_F1"].max() * 10) / 10) or 0.1
    ticks = "".join(f'<span class="mono">{vmax * k / 4:.2f}</span>' for k in range(4))
    rows = [f'<div class="fr2 axisrow"><span></span><div class="axis">{ticks}</div></div>']
    for i, row in top.iterrows():
        w = max(1.0, 100 * max(row["penurunan_F1"], 0) / vmax)
        on = i == 0
        rows.append(f"""<div class="fr2 rv" style="--i:{i}"><div class="lab"><div class="dsp"><u>{i + 1:02d}</u>{esc(labels.get(row['fitur'], row['fitur']))}</div>
          <div class="mono s">{esc(row['fitur'])}</div></div>
          <div class="trk2"><i class="{'on' if on else ''}" style="width:calc((100% - 64px) * {w / 100:.4f})"></i>
          <span class="mono val" style="{'color:#C9D2FF' if on else ''}">{row['penurunan_F1']:.3f}</span></div></div>""")
    pos = imp["penurunan_F1"].clip(lower=0)
    total = pos.sum() or 1
    first = top.iloc[0]
    share_top = pos.iloc[0] / total
    groups = groups or [("Layanan & kepuasan", ["support_contact_count", "survey_satisfaction_score", "customer_rating"])]
    shares = sorted(((t, pos[imp["fitur"].isin(f)].sum() / total) for t, f in groups), key=lambda x: -x[1])
    gmax = max(v for _, v in shares) or 1
    grows = "".join(
        f'<div class="gr"><div class="gk"><span>{esc(t)}</span><span class="mono" style="color:#fff">{v * 100:.0f}%</span></div>'
        f'<div class="gt"><i style="width:{100 * v / gmax:.1f}%;{"background:var(--blue)" if i == 0 else ""}"></i></div></div>'
        for i, (t, v) in enumerate(shares))
    ratio = first["penurunan_F1"] / max(top.iloc[1]["penurunan_F1"], 1e-9)
    insight = f"""<div class="insight rv"><div class="mono">[ Cara membaca ]</div>
      <div class="dsp h3 mt16">Satu fitur <mark>mendominasi</mark>.</div>
      <p class="body mt16" style="color:#BDBDBD">Setiap fitur diacak satu per satu, lalu dilihat seberapa jauh F1 turun.
      Saat <b style="color:#fff">{esc(labels.get(first['fitur'], first['fitur']).lower())}</b> diacak, F1 turun
      {first['penurunan_F1']:.3f}, sekitar {ratio:.0f}× fitur kedua.</p>
      <div class="ist">
        <div><div class="v">{share_top * 100:.0f}<small>%</small></div><div class="mono">Porsi pengaruh fitur teratas</div></div>
        <div><div class="v">{shares[0][1] * 100:.0f}<small>%</small></div><div class="mono">Porsi kelompok {esc(shares[0][0].lower())}</div></div>
      </div>
      <div class="mono mt24">Porsi pengaruh per kelompok fitur</div><div class="grs">{grows}</div>
      <div class="reco dk"><div class="mono" style="color:#fff">Artinya</div><div class="mt8">Pelanggan yang sering menghubungi
      layanan dukungan dan memberi skor kepuasan rendah perlu dipantau lebih dulu.</div></div></div>"""
    dark = f"""<div class="ui darksec"><div class="top rv"><div class="dsp h2" role="heading" aria-level="2">Apa yang memicu retur?</div>
      <span class="mono">Permutation importance · 6 fitur teratas · F1 turun saat fitur diacak</span></div>
      <div class="fxgrid"><div class="chart">{''.join(rows)}</div>{insight}</div></div>"""

    return (f'<div class="dash"><section class="scr s-top bleed">{hero}{kpis}</section>'
            f'<section class="scr"><div class="scr-in">{sec1}</div></section>'
            f'<section class="scr"><div class="scr-in">{sec2}</div></section>'
            f'<section class="scr s-dark bleed">{dark}</section></div>')


# ------------------------------------------------------------------ prediksi
RISK = {
    "Tinggi": (RED, "red", "Hubungi pelanggan lebih dulu, pastikan produk sesuai pesanan sebelum dikirim, "
                           "dan prioritaskan keluhan yang sudah masuk."),
    "Sedang": (AMBER, "amber", "Pantau pesanan ini, kirim informasi pengiriman yang jelas, dan tanggapi kontak "
                               "pelanggan dengan cepat."),
    "Rendah": (GREEN, "green", "Proses pesanan seperti biasa."),
}


def risk_level(p, threshold):
    if p >= threshold:
        return "Tinggi"
    if p >= 0.30:
        return "Sedang"
    return "Rendah"


def result_panel(p, threshold, base_rate, exp=None, fmt=str):
    if p is None:
        return """<div class="ui res cut"><div class="top"><span class="mono ink">Hasil prediksi</span>
          <span class="tag line">Menunggu data</span></div>
          <div class="empty"><div class="mono">Belum ada prediksi</div><div class="dsp">Isi form, lalu tekan prediksi.</div>
          <p class="body mt8">Peluang retur, tingkat risiko, dan faktor penyebabnya muncul di sini.</p></div></div>"""
    level = risk_level(p, threshold)
    color, tone, reco = RISK[level]
    verdict = "Berpotensi diretur" if p >= threshold else "Tidak berpotensi diretur"
    fx = ""
    if exp is not None and not exp.empty:
        vmax = exp["kontribusi"].abs().max()
        rows = []
        for _, r in exp.iterrows():
            up = r["kontribusi"] > 0
            c = RED if up else GREEN
            rows.append(f'<div class="fxr"><span class="n">{esc(r["label"])}</span>'
                        f'<span class="v" style="color:{c}">{r["kontribusi"] * 100:+.0f}%</span>'
                        f'<span class="mono s">Input {esc(fmt(r["nilai_input"]))} · umum {esc(fmt(r["nilai_umum"]))}</span>'
                        f'<span class="trk"><i style="width:{100 * abs(r["kontribusi"]) / vmax:.0f}%;background:{c}"></i></span></div>')
        fx = (f'<div class="fx"><div class="mono ink">Faktor berpengaruh</div><p class="body mt8">Perubahan peluang jika '
              f'fitur diganti ke nilai umumnya. <span style="color:{RED}">Merah</span> menaikkan, '
              f'<span style="color:{GREEN}">hijau</span> menurunkan.</p>{"".join(rows)}</div>')
    elif exp is not None:
        fx = '<div class="fx"><p class="body">Input ini mirip pesanan pada umumnya, tidak ada fitur yang menonjol.</p></div>'
    return f"""<div class="ui res cut"><div class="top"><span class="mono ink">Hasil prediksi · {esc(verdict)}</span>
      <span class="tag {tone}">Risiko {level}</span></div>
      <div class="big">{pct(p)}<small>%</small></div><div class="mono mt8">Peluang pesanan diajukan retur</div>
      <div class="gauge"><i style="width:{p * 100:.1f}%;background:{color}"></i><b style="left:{threshold * 100:.0f}%"></b></div>
      <div class="gscale"><span class="mono">0%</span><span class="mono">Ambang {threshold:.0%}</span><span class="mono">100%</span></div>
      <div class="kv"><div><div class="mono">Ambang</div><div class="v">{threshold:.0%}</div></div>
        <div><div class="mono">Rata-rata retur</div><div class="v">{base_rate:.0%}</div></div>
        <div><div class="mono">Vs rata-rata</div><div class="v">{p / base_rate:.1f}×</div></div></div>
      <div class="reco"><div class="mono ink">Rekomendasi</div><div class="mt8">{esc(reco)}</div></div>{fx}</div>"""


def mobile_result(p, threshold):
    level = risk_level(p, threshold)
    _, tone, _ = RISK[level]
    return (f'<div class="ui mob"><div class="res" style="padding:14px 16px;display:flex;justify-content:space-between;'
            f'align-items:center;gap:10px"><span><span class="mono">Peluang retur</span><br><span class="dsp h3">{pct(p)}%</span>'
            f'</span><span class="tag {tone}">Risiko {level}</span></div><div class="mono mt8">↑ Detail dan faktor ada di atas form</div></div>')


def steps(items):
    return '<div class="ui steps">' + "".join(
        f'<div class="step"><span class="n"><u>{i:02d}</u></span><div><div class="a">{esc(a)}</div>'
        f'<p class="body mt8" style="margin-top:4px">{esc(b)}</p></div></div>' for i, (a, b) in enumerate(items, 1)) + "</div>"


def tags(items):
    return '<div class="ui" style="display:flex;gap:8px;flex-wrap:wrap">' + "".join(
        f'<span class="tag {t}">{esc(x)}</span>' for x, t in items) + "</div>"


# ------------------------------------------------------------------ kamus
def kamus_rows(rows):
    """rows: list of (label, kode, keterangan, rentang)."""
    return '<div class="ui">' + "".join(
        f'<div class="krow"><div><div class="dsp">{esc(a)}</div><div class="mono">{esc(b)}</div></div>'
        f'<p class="body">{esc(c)}</p><div class="r"><div class="mono">{esc(d)}</div></div></div>'
        for a, b, c, d in rows) + "</div>"


def kamus_section(num, title, sub, rows):
    return f"""<div class="ui sec"><div class="rail"><div class="mono blue">{esc(num)} /</div>
      <div class="t">{esc(title)}</div><div class="mono s">{esc(sub)}</div></div>{kamus_rows(rows)}</div>"""


# ------------------------------------------------------------------ footer
def footer(identitas, links):
    ids = " · ".join(esc(v) for k, v in identitas.items() if k != "Nama")
    lk = "".join(link_html(t, u, "mono ink") for _, t, u in links)
    return f"""<div class="ui sfoot"><div class="l"><span class="lg" aria-hidden="true"></span><div>
      <div class="dsp h4">{esc(identitas['Nama'])}</div><div class="mono mt8">{ids}</div></div></div>
      <nav class="r" aria-label="Tautan proyek">{lk}</nav></div>"""
