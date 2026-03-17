"""
app.py — FakeGuard  |  Professional AI Dashboard v3
Run with:  streamlit run app.py
"""

import sys, os, re, textwrap
_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import streamlit as st
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import database as db
import model as mdl

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FakeGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  CSS — Professional Dark AI Dashboard
# ══════════════════════════════════════════════════════════════════════════════
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ── Tokens ─────────────────────────────────────────────── */
:root {
  --bg0        : #06090F;
  --bg1        : #0C1017;
  --bg2        : #111820;
  --bg3        : #17202C;
  --bg4        : #1C2736;

  --green      : #05D180;
  --green-d    : #04A865;
  --green-glow : rgba(5,209,128,.20);
  --green-bg   : rgba(5,209,128,.08);
  --green-bd   : rgba(5,209,128,.22);

  --blue       : #38AEFF;
  --blue-glow  : rgba(56,174,255,.20);
  --blue-bg    : rgba(56,174,255,.08);
  --blue-bd    : rgba(56,174,255,.22);

  --red        : #FF4F6B;
  --red-glow   : rgba(255,79,107,.20);
  --red-bg     : rgba(255,79,107,.08);
  --red-bd     : rgba(255,79,107,.22);

  --amber      : #FFAB2E;
  --amber-bg   : rgba(255,171,46,.08);
  --amber-bd   : rgba(255,171,46,.22);
  --amber-glow : rgba(255,171,46,.20);

  --purple     : #A78BFA;
  --purple-bg  : rgba(167,139,250,.08);
  --purple-bd  : rgba(167,139,250,.22);

  --bd         : rgba(255,255,255,.07);
  --bd2        : rgba(255,255,255,.13);

  --t0         : #EBF0FA;
  --t1         : #9DAEC6;
  --t2         : #607080;
  --t3         : #374050;

  --r          : 14px;
  --r-sm       : 9px;
  --r-lg       : 18px;
  --r-xl       : 22px;
}

/* ── Global ─────────────────────────────────────────────── */
html,body,[class*="css"]{
  font-family:'Outfit',sans-serif !important;
  background:var(--bg0) !important;
  color:var(--t1) !important;
}
#MainMenu,footer,header{visibility:hidden;}
.block-container{padding:0 2.2rem 5rem !important;max-width:1400px !important;}
::-webkit-scrollbar{width:5px;height:5px;}
::-webkit-scrollbar-track{background:var(--bg0);}
::-webkit-scrollbar-thumb{background:var(--bg3);border-radius:99px;}

/* ── Sidebar ────────────────────────────────────────────── */
section[data-testid="stSidebar"]{
  background:var(--bg1) !important;
  border-right:1px solid var(--bd) !important;
  padding:0 !important;
}
section[data-testid="stSidebar"]>div{padding:0 !important;}
section[data-testid="stSidebar"] *{
  font-family:'Outfit',sans-serif !important;
  color:var(--t1) !important;
}
section[data-testid="stSidebar"] .stRadio>label:first-child{display:none !important;}
section[data-testid="stSidebar"] .stRadio input[type="radio"]{display:none !important;}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"]{gap:2px !important;}
section[data-testid="stSidebar"] .stRadio label{
  display:flex !important;align-items:center !important;gap:.7rem !important;
  background:transparent !important;border-radius:var(--r-sm) !important;
  padding:.66rem .9rem .66rem 1.1rem !important;
  font-size:.9rem !important;font-weight:500 !important;
  cursor:pointer !important;transition:all .15s !important;
  border:none !important;color:var(--t2) !important;
}
section[data-testid="stSidebar"] .stRadio label:hover{
  background:var(--bg3) !important;color:var(--t0) !important;
}
section[data-testid="stSidebar"] .stRadio label[data-checked="true"],
section[data-testid="stSidebar"] .stRadio label:has(input:checked){
  background:var(--green-bg) !important;
  color:var(--green) !important;
  font-weight:700 !important;
  box-shadow:inset 3px 0 0 var(--green) !important;
}

/* ── Top bar ────────────────────────────────────────────── */
.topbar{
  display:flex;align-items:center;justify-content:space-between;
  padding:1.8rem 0 1.5rem;border-bottom:1px solid var(--bd);
  margin-bottom:2rem;gap:1rem;flex-wrap:wrap;
}
.page-title{
  font-size:1.6rem;font-weight:800;
  color:var(--t0);margin:0;letter-spacing:-.025em;
}
.page-sub{font-size:.8rem;color:var(--t2);margin:.18rem 0 0;}
.tb-right{display:flex;align-items:center;gap:.7rem;flex-wrap:wrap;}
.searchbar{
  display:flex;align-items:center;gap:.5rem;
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:50px;padding:.44rem 1.1rem;
  font-size:.81rem;color:var(--t2);min-width:195px;
}
.ai-pill{
  display:flex;align-items:center;gap:.45rem;
  background:var(--green-bg);border:1px solid var(--green-bd);
  border-radius:50px;padding:.38rem .95rem;
  font-size:.75rem;font-weight:700;color:var(--green);
}
.pulse{
  width:7px;height:7px;border-radius:50%;
  background:var(--green);
  box-shadow:0 0 7px var(--green);
  animation:pulse 2s ease-in-out infinite;
}

/* ── KPI cards ──────────────────────────────────────────── */
.kcard{
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:var(--r-lg);padding:1.3rem 1.5rem;
  position:relative;overflow:hidden;
  transition:transform .2s,border-color .2s,box-shadow .2s;
}
.kcard:hover{transform:translateY(-2px);}
.kcard::before{content:'';position:absolute;top:0;left:0;right:0;height:2px;}
.kcard.c-green::before{background:linear-gradient(90deg,var(--green),transparent);}
.kcard.c-blue::before {background:linear-gradient(90deg,var(--blue), transparent);}
.kcard.c-red::before  {background:linear-gradient(90deg,var(--red),  transparent);}
.kcard.c-amber::before{background:linear-gradient(90deg,var(--amber),transparent);}
.kcard.c-purple::before{background:linear-gradient(90deg,var(--purple),transparent);}
.kcard.c-green:hover{border-color:var(--green-bd);box-shadow:0 0 24px var(--green-glow);}
.kcard.c-blue:hover {border-color:var(--blue-bd); box-shadow:0 0 24px var(--blue-glow);}
.kcard.c-red:hover  {border-color:var(--red-bd);  box-shadow:0 0 24px var(--red-glow);}
.kcard.c-amber:hover{border-color:var(--amber-bd);box-shadow:0 0 24px var(--amber-glow);}
.ki{
  width:38px;height:38px;border-radius:9px;
  display:flex;align-items:center;justify-content:center;
  font-size:.95rem;margin-bottom:.75rem;
}
.ki.c-green{background:var(--green-bg);}
.ki.c-blue {background:var(--blue-bg);}
.ki.c-red  {background:var(--red-bg);}
.ki.c-amber{background:var(--amber-bg);}
.ki.c-purple{background:var(--purple-bg);}
.klabel{font-size:.68rem;font-weight:700;text-transform:uppercase;
        letter-spacing:.1em;color:var(--t2);margin:0 0 .3rem;}
.kval{font-family:'JetBrains Mono',monospace;font-size:1.95rem;
      font-weight:700;color:var(--t0);margin:0;line-height:1;}
.ksub{font-size:.73rem;color:var(--t2);margin:.3rem 0 0;}

/* ── Generic card ───────────────────────────────────────── */
.card{
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:var(--r-lg);padding:1.45rem 1.6rem;
}
.sh{font-size:.72rem;font-weight:700;text-transform:uppercase;
    letter-spacing:.1em;color:var(--t2);margin:0 0 1.1rem;}

/* ── Step cards ─────────────────────────────────────────── */
.scard{
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:var(--r-lg);padding:1.3rem 1.4rem;
  transition:border-color .2s,box-shadow .2s;height:100%;
}
.scard:hover{border-color:var(--blue-bd);box-shadow:0 0 22px var(--blue-glow);}
.snum{font-family:'JetBrains Mono',monospace;font-size:1.5rem;
      font-weight:700;color:var(--t3);line-height:1;margin-bottom:.6rem;}
.stitle{font-size:.9rem;font-weight:700;color:var(--t0);margin:0 0 .3rem;}
.sbody{font-size:.8rem;color:var(--t2);margin:0;line-height:1.65;}

/* ── Result card ────────────────────────────────────────── */
.rcard{
  border-radius:var(--r-lg);padding:1.6rem 1.8rem;
  margin-top:1rem;animation:fadeUp .4s cubic-bezier(.4,0,.2,1);
}
.rcard.real{background:var(--green-bg);border:1px solid var(--green-bd);box-shadow:0 0 28px var(--green-glow);}
.rcard.fake{background:var(--red-bg);  border:1px solid var(--red-bd);  box-shadow:0 0 28px var(--red-glow);}
.rh{font-size:1.35rem;font-weight:800;letter-spacing:-.02em;margin:0 0 .25rem;}
.rh.real{color:var(--green);}
.rh.fake{color:var(--red);}
.rd{font-size:.87rem;color:var(--t1);margin:0;line-height:1.6;}
.cbadge{text-align:center;border-radius:var(--r-sm);padding:.75rem 1rem;min-width:86px;flex-shrink:0;}
.cbadge.real{background:var(--green-bg);border:1px solid var(--green-bd);}
.cbadge.fake{background:var(--red-bg);border:1px solid var(--red-bd);}
.cpct{font-family:'JetBrains Mono',monospace;font-size:1.55rem;font-weight:700;line-height:1;}
.cpct.real{color:var(--green);}
.cpct.fake{color:var(--red);}
.clbl{font-size:.62rem;font-weight:700;text-transform:uppercase;
      letter-spacing:.07em;color:var(--t2);margin-top:.15rem;}

/* ── Confidence bar ─────────────────────────────────────── */
.btrack{background:var(--bg4);border-radius:999px;height:8px;
        overflow:hidden;margin:.7rem 0 .2rem;}
.bfill{height:100%;border-radius:999px;
       transition:width .9s cubic-bezier(.4,0,.2,1);}

/* ── Stat chips ─────────────────────────────────────────── */
.chips{display:flex;gap:.5rem;flex-wrap:wrap;margin-top:.9rem;}
.chip{background:var(--bg3);border:1px solid var(--bd2);
      border-radius:50px;padding:.28rem .8rem;
      font-size:.73rem;font-weight:600;color:var(--t2);}
.chip b{color:var(--t0);font-weight:700;}

/* ── AI Explanation box ─────────────────────────────────── */
.explain-box{
  background:var(--bg3);border:1px solid var(--blue-bd);
  border-radius:var(--r-lg);padding:1.4rem 1.6rem;
  margin-top:1rem;animation:fadeUp .5s cubic-bezier(.4,0,.2,1);
  box-shadow:0 0 20px var(--blue-glow);
}
.explain-head{
  font-size:.78rem;font-weight:700;text-transform:uppercase;
  letter-spacing:.1em;color:var(--blue);margin:0 0 .9rem;
  display:flex;align-items:center;gap:.45rem;
}
.explain-text{font-size:.87rem;color:var(--t1);line-height:1.75;margin:0;}
.word-fake{
  background:var(--red-bg);color:var(--red);
  border:1px solid var(--red-bd);border-radius:4px;
  padding:.05rem .35rem;font-weight:600;
}
.word-real{
  background:var(--green-bg);color:var(--green);
  border:1px solid var(--green-bd);border-radius:4px;
  padding:.05rem .35rem;font-weight:600;
}
.evidence-row{
  display:flex;align-items:center;gap:.7rem;
  padding:.5rem 0;border-bottom:1px solid var(--bd);
}
.evidence-row:last-child{border-bottom:none;padding-bottom:0;}
.ebar-wrap{flex:1;background:var(--bg4);border-radius:999px;height:6px;overflow:hidden;}
.ebar{height:100%;border-radius:999px;}
.eword{font-size:.8rem;font-weight:600;min-width:110px;color:var(--t0);}
.escore{font-family:'JetBrains Mono',monospace;font-size:.72rem;
        color:var(--t2);min-width:42px;text-align:right;}

/* ── History rows ───────────────────────────────────────── */
.hrow{
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:var(--r);padding:.88rem 1.1rem;
  margin-bottom:.5rem;transition:all .15s;
}
.hrow:hover{transform:translateX(3px);}
.hrow.fake{border-left:3px solid var(--red);}
.hrow.real{border-left:3px solid var(--green);}
.hrow.fake:hover{border-color:var(--red-bd);box-shadow:0 0 18px var(--red-glow);}
.hrow.real:hover{border-color:var(--green-bd);box-shadow:0 0 18px var(--green-glow);}
.hmeta{display:flex;justify-content:space-between;align-items:center;
       flex-wrap:wrap;gap:.4rem;margin-bottom:.3rem;}
.htime{font-family:'JetBrains Mono',monospace;font-size:.69rem;color:var(--t3);}
.htext{font-size:.83rem;color:var(--t2);line-height:1.5;margin:0;}

/* ── Badge ──────────────────────────────────────────────── */
.badge{font-size:.65rem;font-weight:700;letter-spacing:.06em;
       text-transform:uppercase;padding:.18rem .65rem;
       border-radius:50px;border:1px solid;}
.badge.fake{background:var(--red-bg);color:var(--red);border-color:var(--red-bd);}
.badge.real{background:var(--green-bg);color:var(--green);border-color:var(--green-bd);}

/* ── Info blocks (model page) ───────────────────────────── */
.iblock{
  background:var(--bg2);border:1px solid var(--bd);
  border-radius:var(--r);padding:1.1rem 1.3rem;
  margin-bottom:.65rem;transition:border-color .2s;
}
.iblock:hover{border-color:var(--bd2);}
.iblock.warn{background:var(--amber-bg);border-color:var(--amber-bd);}
.iblock h4{font-size:.88rem;font-weight:700;margin:0 0 .4rem;color:var(--t0);}
.iblock p{font-size:.81rem;color:var(--t2);margin:0;line-height:1.65;}

/* ── Tips ───────────────────────────────────────────────── */
.tip{display:flex;gap:.65rem;align-items:flex-start;
     padding:.7rem 0;border-bottom:1px solid var(--bd);}
.tip:last-child{border-bottom:none;padding-bottom:0;}
.tipico{font-size:.95rem;flex-shrink:0;margin-top:.06rem;}
.tiptit{font-size:.83rem;font-weight:700;margin:0 0 .1rem;color:var(--t0);}
.tipdesc{font-size:.77rem;color:var(--t2);margin:0;line-height:1.55;}

/* ── Table ──────────────────────────────────────────────── */
.htable{width:100%;border-collapse:collapse;font-size:.82rem;}
.htable th{
  background:var(--bg3);color:var(--t2);font-size:.68rem;
  font-weight:700;text-transform:uppercase;letter-spacing:.09em;
  padding:.65rem 1rem;text-align:left;border-bottom:1px solid var(--bd2);
}
.htable td{
  padding:.65rem 1rem;color:var(--t1);
  border-bottom:1px solid var(--bd);vertical-align:middle;
}
.htable tr:last-child td{border-bottom:none;}
.htable tr:hover td{background:var(--bg3);}

/* ── Streamlit overrides ────────────────────────────────── */
.stButton>button{
  background:linear-gradient(135deg,var(--green),var(--green-d)) !important;
  color:#021A0C !important;border:none !important;
  border-radius:var(--r-sm) !important;
  padding:.62rem 1.7rem !important;
  font-family:'Outfit',sans-serif !important;
  font-size:.88rem !important;font-weight:800 !important;
  letter-spacing:.01em !important;
  box-shadow:0 3px 14px var(--green-glow) !important;
  transition:all .15s !important;
}
.stButton>button:hover{
  opacity:.9 !important;transform:translateY(-1px) !important;
  box-shadow:0 6px 22px var(--green-glow) !important;
}
.stButton>button:active{transform:translateY(0) !important;}

.stTextArea textarea{
  background:var(--bg3) !important;
  border:1.5px solid var(--bd2) !important;
  border-radius:var(--r) !important;
  font-family:'Outfit',sans-serif !important;
  font-size:.88rem !important;color:var(--t0) !important;
  caret-color:var(--green) !important;
  transition:border-color .2s,box-shadow .2s !important;
  resize:vertical !important;
}
.stTextArea textarea::placeholder{color:var(--t3) !important;}
.stTextArea textarea:focus{
  border-color:var(--green) !important;
  box-shadow:0 0 0 3px var(--green-glow) !important;
  background:var(--bg2) !important;
}
.stTextArea label{
  font-size:.7rem !important;font-weight:700 !important;
  text-transform:uppercase !important;letter-spacing:.09em !important;
  color:var(--t2) !important;
}
.stSelectbox>div>div{
  background:var(--bg2) !important;border-color:var(--bd2) !important;
  border-radius:var(--r-sm) !important;color:var(--t0) !important;
  font-size:.86rem !important;
}
.streamlit-expanderHeader{
  background:var(--bg3) !important;border:1px solid var(--bd) !important;
  border-radius:var(--r-sm) !important;color:var(--t1) !important;
  font-size:.85rem !important;font-weight:600 !important;
}
.streamlit-expanderContent{
  background:var(--bg2) !important;border:1px solid var(--bd) !important;
  border-top:none !important;
}
.stAlert{border-radius:var(--r) !important;}
.stSpinner>div{border-top-color:var(--green) !important;}
hr{border-color:var(--bd) !important;margin:1.4rem 0 !important;}

/* ── Matplotlib charts ──────────────────────────────────── */
.stPlot,.element-container:has(img){background:transparent !important;}

/* ── Animations ─────────────────────────────────────────── */
@keyframes fadeUp{
  from{opacity:0;transform:translateY(16px);}
  to{opacity:1;transform:translateY(0);}
}
@keyframes pulse{
  0%,100%{opacity:1;box-shadow:0 0 7px var(--green);}
  50%{opacity:.6;box-shadow:0 0 14px var(--green);}
}
</style>"""

st.markdown(CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════════════════════════════
for k, v in [("page","Dashboard"),("last_result",None),("analyze_text",""),("clear_requested",False)]:
    if k not in st.session_state:
        st.session_state[k] = v


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def load_pipeline():
    if not mdl.model_exists():
        subprocess.run([sys.executable, os.path.join(_DIR,"train.py")], check=True)
    return mdl.load_model()


# ══════════════════════════════════════════════════════════════════════════════
#  AI EXPLANATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def get_explanation(text: str, label: str, top_n: int = 8):
    """
    Returns (summary_text, highlighted_html, evidence_list).
    evidence_list: [(word, score, direction)] sorted by |score|
    """
    try:
        pipe = load_pipeline()
        vec  = pipe.named_steps["tfidf"]
        clf  = pipe.named_steps["clf"]

        tfidf_matrix = vec.transform([text])
        feature_names = vec.get_feature_names_out()
        coefs = clf.coef_[0]          # positive = REAL, negative = FAKE
        # NOTE: class 0 = FAKE, class 1 = REAL
        # coef_ for a binary LR is shape (1, n_features)
        # positive coef → pushes toward class 1 (REAL)
        # negative coef → pushes toward class 0 (FAKE)

        nonzero_indices = tfidf_matrix.nonzero()[1]
        tfidf_vals = np.array(tfidf_matrix[0, nonzero_indices]).flatten()

        # Weighted contribution per token
        contributions = []
        for idx, tval in zip(nonzero_indices, tfidf_vals):
            word  = feature_names[idx]
            score = float(coefs[idx]) * float(tval)  # + = REAL, - = FAKE
            contributions.append((word, score))

        contributions.sort(key=lambda x: abs(x[1]), reverse=True)
        top = contributions[:top_n]

        fake_words = [w for w, s in top if s < 0]
        real_words = [w for w, s in top if s > 0]

        # ── Highlighted HTML ──────────────────────────────────────────
        snippet = text[:900]
        words_in_text = set(re.findall(r'\b\w+\b', snippet.lower()))
        highlighted = snippet
        for word in set(fake_words):
            if word in words_in_text:
                pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                highlighted = pattern.sub(
                    lambda m: f'<span class="word-fake">{m.group()}</span>', highlighted)
        for word in set(real_words):
            if word in words_in_text:
                pattern = re.compile(r'\b' + re.escape(word) + r'\b', re.IGNORECASE)
                highlighted = pattern.sub(
                    lambda m: f'<span class="word-real">{m.group()}</span>', highlighted)

        # ── Natural-language summary ──────────────────────────────────
        if label == "FAKE":
            triggers = ", ".join(f'<span class="word-fake">{w}</span>'
                                 for w in fake_words[:4]) if fake_words else "pattern analysis"
            credible = ", ".join(f'<span class="word-real">{w}</span>'
                                 for w in real_words[:2]) if real_words else "none detected"
            summary = (
                f"The model flagged this article as <strong style='color:var(--red)'>FAKE</strong> "
                f"based on linguistic patterns. Key misinformation signals: {triggers}. "
                f"Credibility indicators present: {credible}. "
                f"Fake news articles often use emotionally charged language, vague sourcing "
                f"and sensational phrasing to mislead readers."
            )
        else:
            triggers = ", ".join(f'<span class="word-real">{w}</span>'
                                 for w in real_words[:4]) if real_words else "pattern analysis"
            concerning = ", ".join(f'<span class="word-fake">{w}</span>'
                                   for w in fake_words[:2]) if fake_words else "none detected"
            summary = (
                f"The model classified this article as <strong style='color:var(--green)'>REAL</strong>. "
                f"Key credibility signals: {triggers}. "
                f"Misinformation markers detected: {concerning}. "
                f"Real news articles typically cite institutions, researchers and verified data."
            )

        # ── Evidence list for bar chart ────────────────────────────────
        evidence = [(w, s) for w, s in top[:6]]

        return summary, highlighted, evidence

    except Exception:
        return ("Explanation unavailable for this article.", text[:900], [])


# ══════════════════════════════════════════════════════════════════════════════
#  CHART HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def pie_chart(n_real: int, n_fake: int):
    fig, ax = plt.subplots(figsize=(4, 4), facecolor="#111820")
    if n_real == 0 and n_fake == 0:
        ax.text(.5, .5, "No data yet", ha="center", va="center",
                color="#607080", fontsize=11, transform=ax.transAxes)
        ax.axis("off")
    else:
        sizes  = [n_real, n_fake]
        colors = ["#05D180", "#FF4F6B"]
        wedge_props = dict(width=0.52, edgecolor="#111820", linewidth=3)
        wedges, _ = ax.pie(
            sizes, colors=colors, wedgeprops=wedge_props,
            startangle=90, counterclock=False,
        )
        # Shadow
        for w in wedges:
            w.set_linewidth(0)
        total = n_real + n_fake
        ax.text(0, 0.07, f"{total}", ha="center", va="center",
                fontsize=20, fontweight="bold", color="#EBF0FA",
                fontfamily="monospace")
        ax.text(0, -0.18, "total", ha="center", va="center",
                fontsize=9, color="#607080")
    fig.patch.set_alpha(0)
    ax.set_facecolor("#111820")
    plt.tight_layout(pad=0.5)
    return fig


def evidence_bars(evidence: list):
    """Horizontal bar chart of word contributions."""
    if not evidence:
        return None
    words  = [e[0] for e in evidence][::-1]
    scores = [e[1] for e in evidence][::-1]
    colors = ["#05D180" if s > 0 else "#FF4F6B" for s in scores]
    vals   = [abs(s) for s in scores]
    max_v  = max(vals) if vals else 1

    fig, ax = plt.subplots(figsize=(4.5, len(words) * 0.55 + 0.4),
                           facecolor="#17202C")
    bars = ax.barh(words, vals, color=colors, height=0.55,
                   edgecolor="none", zorder=2)
    ax.set_xlim(0, max_v * 1.3)
    ax.set_facecolor("#17202C")
    ax.tick_params(colors="#607080", labelsize=8)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_visible(False)
    for bar, val, color in zip(bars, vals, colors):
        ax.text(val + max_v * 0.03, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left",
                fontsize=7.5, color=color, fontfamily="monospace")
    ax.yaxis.set_tick_params(pad=4)
    for label in ax.get_yticklabels():
        label.set_color("#9DAEC6")
        label.set_fontsize(8.5)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#1C2736", linewidth=1)
    fig.patch.set_alpha(0)
    plt.tight_layout(pad=0.5)
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="padding:1.7rem 1.3rem 1.3rem;border-bottom:1px solid var(--bd);">
      <div style="display:flex;align-items:center;gap:.75rem;">
        <div style="width:40px;height:40px;border-radius:11px;
                    background:linear-gradient(135deg,#05D18022,#05D18044);
                    border:1px solid var(--green-bd);
                    display:flex;align-items:center;justify-content:center;
                    font-size:1.2rem;box-shadow:0 0 18px var(--green-glow);">🛡️</div>
        <div>
          <div style="font-size:1.02rem;font-weight:800;color:var(--t0);
                      letter-spacing:-.015em;line-height:1.2;">FakeGuard AI</div>
          <div style="font-size:.68rem;color:var(--t2);margin-top:.07rem;">
            News Verification System
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    NAV = {
        "Dashboard"        : ("⊞", "Dashboard"),
        "Analyze News"     : ("◎", "Analyze News"),
        "Model Information": ("◈", "Model Info"),
        "History"          : ("◷", "History"),
    }
    keys   = list(NAV.keys())
    labels = [f"{v[0]}   {v[1]}" for v in NAV.values()]
    try:    cur = keys.index(st.session_state.page)
    except: cur = 0

    st.markdown('<div style="padding:.5rem .7rem;">', unsafe_allow_html=True)
    chosen = st.radio("nav", labels, index=cur, label_visibility="hidden")
    st.session_state.page = keys[labels.index(chosen)]
    st.markdown("</div>", unsafe_allow_html=True)

    # Footer
    st.markdown("""
    <div style="position:absolute;bottom:0;left:0;right:0;
                padding:.9rem 1.3rem;border-top:1px solid var(--bd);
                background:var(--bg1);">
      <div style="display:flex;align-items:center;gap:.45rem;margin-bottom:.3rem;">
        <div class="pulse"></div>
        <span style="font-size:.7rem;font-weight:700;color:var(--green);">Model Online</span>
      </div>
      <p style="font-size:.67rem;color:var(--t3);margin:0;
                font-family:'JetBrains Mono',monospace;line-height:1.7;">
        TF-IDF + LogReg · v3.0<br>© 2025 FakeGuard AI
      </p>
    </div>
    """, unsafe_allow_html=True)

page = st.session_state.page


# ── Topbar helper ─────────────────────────────────────────────────────────────
def topbar(title: str, sub: str = ""):
    sh = f'<p class="page-sub">{sub}</p>' if sub else ""
    st.markdown(f"""
    <div class="topbar">
      <div><h1 class="page-title">{title}</h1>{sh}</div>
      <div class="tb-right">
        <div class="searchbar">
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none"
               stroke="currentColor" stroke-width="2.2" style="opacity:.4;">
            <circle cx="11" cy="11" r="8"/>
            <path d="M21 21l-4.35-4.35" stroke-linecap="round"/>
          </svg>
          Search anything…
        </div>
        <div class="ai-pill"><div class="pulse"></div> AI Active</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ── KPI helper ────────────────────────────────────────────────────────────────
def kpi(col, val, label, sub, icon, c):
    with col:
        st.markdown(f"""
        <div class="kcard c-{c}">
          <div class="ki c-{c}">{icon}</div>
          <p class="klabel">{label}</p>
          <p class="kval">{val}</p>
          <p class="ksub">{sub}</p>
        </div>""", unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD (Analytics)
# ══════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    topbar("Dashboard", "Real-time analytics — your AI news verification overview")

    records = db.fetch_history(200)
    total   = len(records)
    n_fake  = sum(1 for r in records if r["prediction"] == "FAKE")
    n_real  = total - n_fake
    rate    = f"{round(n_fake/total*100)}%" if total else "—"
    avg_conf = (sum(r["confidence"] for r in records) / total * 100) if total else 0

    # ── KPI strip ─────────────────────────────────────────────────────────────
    c1,c2,c3,c4,c5 = st.columns(5, gap="small")
    kpi(c1, str(total),           "Total Analyzed",   "All time",               "◉", "blue")
    kpi(c2, str(n_fake),          "Fake Flagged",     "Misinformation",         "✕", "red")
    kpi(c3, str(n_real),          "Real Verified",    "Authentic articles",     "✓", "green")
    kpi(c4, rate,                 "Fake Rate",         "Detection ratio",        "◈", "amber")
    kpi(c5, f"{avg_conf:.0f}%",   "Avg Confidence",   "Model certainty",        "⬡", "purple")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 2: chart + how it works + quick actions ────────────────────────────
    chart_col, steps_col = st.columns([1, 2], gap="large")

    with chart_col:
        st.markdown('<p class="sh">Prediction Distribution</p>', unsafe_allow_html=True)
        st.markdown('<div class="card" style="padding:1.2rem;">', unsafe_allow_html=True)

        fig = pie_chart(n_real, n_fake)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Legend
        st.markdown(f"""
        <div style="display:flex;justify-content:center;gap:1.4rem;
                    margin-top:.5rem;padding-bottom:.3rem;">
          <div style="display:flex;align-items:center;gap:.4rem;">
            <div style="width:10px;height:10px;border-radius:50%;
                        background:var(--green);"></div>
            <span style="font-size:.78rem;color:var(--t1);">Real ({n_real})</span>
          </div>
          <div style="display:flex;align-items:center;gap:.4rem;">
            <div style="width:10px;height:10px;border-radius:50%;
                        background:var(--red);"></div>
            <span style="font-size:.78rem;color:var(--t1);">Fake ({n_fake})</span>
          </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with steps_col:
        st.markdown('<p class="sh">How It Works</p>', unsafe_allow_html=True)
        s1,s2,s3 = st.columns(3, gap="small")
        for col, num, title, body in [
            (s1,"01","Paste Article",
             "Copy the full article text — headline, byline and body — into the Analyze panel."),
            (s2,"02","AI Analysis",
             "TF-IDF converts text to 50k feature vectors. Logistic Regression scores each feature."),
            (s3,"03","Verdict + Explain",
             "Receive REAL or FAKE verdict, confidence score and word-level AI explanation."),
        ]:
            with col:
                st.markdown(f"""
                <div class="scard">
                  <div class="snum">{num}</div>
                  <p class="stitle">{title}</p>
                  <p class="sbody">{body}</p>
                </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Model accuracy banner
        st.markdown("""
        <div style="background:var(--blue-bg);border:1px solid var(--blue-bd);
                    border-radius:var(--r-lg);padding:1.05rem 1.4rem;
                    display:flex;align-items:center;justify-content:space-between;
                    flex-wrap:wrap;gap:.8rem;box-shadow:0 0 22px var(--blue-glow);">
          <div>
            <p style="font-size:.68rem;font-weight:700;text-transform:uppercase;
                      letter-spacing:.1em;color:var(--blue);margin:0 0 .18rem;">
              Model Performance
            </p>
            <p style="font-size:.82rem;color:var(--t1);margin:0;">
              TF-IDF + Logistic Regression · Held-out test split
            </p>
          </div>
          <div style="font-family:'JetBrains Mono',monospace;font-size:2rem;
                      font-weight:700;color:var(--blue);line-height:1;
                      text-shadow:0 0 20px var(--blue-glow);">~97%</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("◎   Open Analyzer", use_container_width=True):
            st.session_state.page = "Analyze News"
            st.rerun()

    # ── Recent history table ───────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<p class="sh">Recent Activity</p>', unsafe_allow_html=True)

    if not records:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2.5rem;">
          <p style="color:var(--t3);font-size:.88rem;margin:0;">
            No activity yet. Analyze your first article to see results here.
          </p>
        </div>""", unsafe_allow_html=True)
    else:
        recent = records[:10]
        rows_html = ""
        for rec in recent:
            fake  = rec["prediction"] == "FAKE"
            cls   = "fake" if fake else "real"
            pct   = round(rec["confidence"] * 100, 1)
            prev  = rec["news_text"][:120] + ("…" if len(rec["news_text"]) > 120 else "")
            badge = f'<span class="badge {cls}">{rec["prediction"]}</span>'
            conf_bar = (
                f'<div style="display:flex;align-items:center;gap:.5rem;">'
                f'<div style="flex:1;background:var(--bg4);border-radius:999px;height:5px;overflow:hidden;">'
                f'<div style="height:100%;border-radius:999px;width:{pct}%;'
                f'background:{"var(--red)" if fake else "var(--green)"};"></div></div>'
                f'<span style="font-family:JetBrains Mono,monospace;font-size:.72rem;'
                f'color:{"var(--red)" if fake else "var(--green)"};">{pct}%</span></div>'
            )
            rows_html += (
                f"<tr>"
                f"<td style='font-family:JetBrains Mono,monospace;font-size:.72rem;"
                f"color:var(--t3);'>{rec['analyzed_at']}</td>"
                f"<td>{badge}</td>"
                f"<td style='max-width:420px;'>{prev}</td>"
                f"<td style='min-width:130px;'>{conf_bar}</td>"
                f"</tr>"
            )

        st.markdown(f"""
        <div class="card" style="padding:0;overflow:hidden;">
          <table class="htable">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Verdict</th>
                <th>Article Preview</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("View full history →", use_container_width=False):
            st.session_state.page = "History"
            st.rerun()



# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — ANALYZE NEWS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Analyze News":
    topbar("Analyze News", "Paste an article — AI verdict, confidence score and explanation appear instantly")

    main, side = st.columns([11, 7], gap="large")

    # ────────────────────────── MAIN COLUMN ──────────────────────────────────
    with main:

        # Input card
        st.markdown('<div class="card" style="border-color:var(--bd2);">', unsafe_allow_html=True)
        st.markdown('<p class="sh">Article Input</p>', unsafe_allow_html=True)

        # Handle clear request: reset state BEFORE widget instantiation
        if st.session_state.clear_requested:
            st.session_state.analyze_text = ""
            st.session_state.last_result = None
            st.session_state.clear_requested = False

        news_text = st.text_area(
            "PASTE YOUR ARTICLE",
            key="analyze_text",             # bind input to session state
            height=245,
            placeholder=(
                "Paste the full news article here…\n\n"
                "— Include the headline, byline and body for best accuracy.\n"
                "— English language articles only.\n"
                "— Articles with 100+ words give the most reliable results."
            ),
        )
        wc = len(news_text.split()) if news_text.strip() else 0
        st.markdown(
            f"<p style='font-size:.71rem;color:var(--t3);text-align:right;"
            f"margin-top:-.3rem;margin-bottom:.7rem;"
            f"font-family:JetBrains Mono,monospace;'>"
            f"{wc} words · {len(news_text)} chars</p>",
            unsafe_allow_html=True,
        )

        b1, b2 = st.columns([5, 1])
        with b1: clicked = st.button("◎  Analyze Article", use_container_width=True)
        with b2:
            if st.button("✕ Clear", use_container_width=True):
                st.session_state.clear_requested = True
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

        # Run model
        if clicked:
            if not news_text.strip():
                st.warning("⚠️  Please paste a news article before running analysis.")
            else:
                try:
                    load_pipeline()
                    with st.spinner("Running AI analysis…"):
                        label, confidence = mdl.predict(news_text)
                    db.save_analysis(news_text, label, confidence)
                    st.session_state.last_result = {
                        "text": news_text, "label": label, "confidence": confidence,
                    }
                except FileNotFoundError:
                    st.error("Model not found. Please train it first.")
                    if st.button("Train model now"):
                        with st.spinner("Training (~10 s)…"):
                            subprocess.run(
                                [sys.executable, os.path.join(_DIR,"train.py")], check=True)
                        st.rerun()

        # ── Result card ────────────────────────────────────────────────────────
        r = st.session_state.last_result
        if r:
            lbl   = r["label"]
            pct   = round(r["confidence"] * 100, 1)
            fake  = lbl == "FAKE"
            cls   = "fake" if fake else "real"
            hcol  = "var(--red)" if fake else "var(--green)"
            icon  = "✕  " if fake else "✓  "
            head  = "Fake News Detected" if fake else "Real News Confirmed"
            desc  = (
                f"The model flagged this article as likely misinformation with "
                f"<strong style='color:var(--red);'>{pct}%</strong> confidence. "
                f"Review the AI Explanation below for detailed insights."
                if fake else
                f"The model determined this article appears authentic with "
                f"<strong style='color:var(--green);'>{pct}%</strong> confidence. "
                f"Review the AI Explanation below for detailed insights."
            )
            bar_c = "var(--red)" if fake else "var(--green)"
            glow  = "var(--red-glow)" if fake else "var(--green-glow)"

            st.markdown(f"""
            <div class="rcard {cls}">
              <div style="display:flex;align-items:flex-start;
                          justify-content:space-between;gap:1.2rem;">
                <div style="flex:1;">
                  <p class="rh {cls}">{icon}{head}</p>
                  <p class="rd">{desc}</p>
                </div>
                <div class="cbadge {cls}">
                  <div class="cpct {cls}">{pct}%</div>
                  <div class="clbl">confidence</div>
                </div>
              </div>

              <div>
                <div style="display:flex;justify-content:space-between;
                            font-size:.69rem;font-weight:700;text-transform:uppercase;
                            letter-spacing:.09em;color:var(--t2);
                            margin-bottom:.22rem;margin-top:.9rem;">
                  <span>Model Confidence</span>
                  <span style="font-family:'JetBrains Mono',monospace;">{pct}%</span>
                </div>
                <div class="btrack">
                  <div class="bfill"
                       style="width:{pct}%;background:{bar_c};
                              box-shadow:0 0 10px {glow};"></div>
                </div>
              </div>

              <div class="chips">
                <div class="chip">Verdict &nbsp;<b style="color:{hcol};">{lbl}</b></div>
                <div class="chip">Confidence &nbsp;<b>{pct}%</b></div>
                <div class="chip">Words &nbsp;<b>{len(r['text'].split())}</b></div>
                <div class="chip">Chars &nbsp;<b>{len(r['text'])}</b></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            # ── AI Explanation ─────────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            with st.spinner("Generating AI explanation…"):
                summary, highlighted, evidence = get_explanation(r["text"], lbl)

            explain_col, evid_col = st.columns([3, 2], gap="medium")

            with explain_col:
                st.markdown(f"""
                <div class="explain-box">
                  <div class="explain-head">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none"
                         stroke="currentColor" stroke-width="2.5">
                      <circle cx="12" cy="12" r="10"/>
                      <path d="M12 16v-4M12 8h.01"/>
                    </svg>
                    AI Explanation
                  </div>
                  <p class="explain-text">{summary}</p>
                  <hr style="margin:1rem 0;border-color:var(--bd);">
                  <p class="sh" style="margin-bottom:.6rem;">Highlighted Article Snippet</p>
                  <p style="font-size:.82rem;color:var(--t1);line-height:1.8;
                             white-space:pre-wrap;">{highlighted}{'…' if len(r['text'])>900 else ''}</p>
                  <div style="display:flex;gap:1rem;margin-top:.9rem;">
                    <div style="display:flex;align-items:center;gap:.35rem;">
                      <span class="word-fake">word</span>
                      <span style="font-size:.72rem;color:var(--t2);">= misinformation signal</span>
                    </div>
                    <div style="display:flex;align-items:center;gap:.35rem;">
                      <span class="word-real">word</span>
                      <span style="font-size:.72rem;color:var(--t2);">= credibility signal</span>
                    </div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

            with evid_col:
                st.markdown('<p class="sh" style="margin-top:.3rem;">Feature Importance</p>',
                            unsafe_allow_html=True)
                if evidence:
                    fig2 = evidence_bars(evidence)
                    if fig2:
                        st.pyplot(fig2, use_container_width=True)
                        plt.close(fig2)
                    st.markdown("""
                    <p style="font-size:.72rem;color:var(--t3);margin-top:.4rem;line-height:1.5;">
                      Bar length = contribution strength.<br>
                      <span style="color:var(--green);">■</span> green = pushes toward REAL &nbsp;
                      <span style="color:var(--red);">■</span> red = pushes toward FAKE
                    </p>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(
                        "<p style='font-size:.82rem;color:var(--t3);'>No feature data.</p>",
                        unsafe_allow_html=True,
                    )

    # ────────────────────────── SIDE COLUMN ──────────────────────────────────
    with side:

        # Tips
        st.markdown("""
        <div class="card">
          <p class="sh">Analysis Guide</p>
          <div class="tip">
            <span class="tipico">◉</span>
            <div>
              <p class="tiptit">Use full articles</p>
              <p class="tipdesc">Include the headline, byline and body text for highest accuracy.</p>
            </div>
          </div>
          <div class="tip">
            <span class="tipico">◈</span>
            <div>
              <p class="tiptit">English only</p>
              <p class="tipdesc">The model was trained on English-language news articles.</p>
            </div>
          </div>
          <div class="tip">
            <span class="tipico">◎</span>
            <div>
              <p class="tiptit">100+ words recommended</p>
              <p class="tipdesc">Very short snippets reduce accuracy significantly.</p>
            </div>
          </div>
          <div class="tip">
            <span class="tipico">⚖</span>
            <div>
              <p class="tiptit">Cross-check results</p>
              <p class="tipdesc">Always verify with trusted news sources before concluding.</p>
            </div>
          </div>
          <div class="tip">
            <span class="tipico">⬡</span>
            <div>
              <p class="tiptit">Read the explanation</p>
              <p class="tipdesc">Highlighted words show exactly which signals drove the verdict.</p>
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Quick stats
        records = db.fetch_history(200)
        if records:
            total  = len(records)
            n_fake = sum(1 for r2 in records if r2["prediction"] == "FAKE")
            n_real = total - n_fake

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""
            <div class="card">
              <p class="sh">Session Stats</p>
              {''.join([
                f'<div style="display:flex;justify-content:space-between;align-items:center;'
                f'padding:.5rem 0;border-bottom:1px solid var(--bd);">'
                f'<span style="font-size:.8rem;color:var(--t2);">{lbl2}</span>'
                f'<span style="font-family:JetBrains Mono,monospace;font-size:.81rem;'
                f'font-weight:700;color:{col2};">{val2}</span></div>'
                for lbl2, val2, col2 in [
                  ("Total analyzed", str(total), "var(--t0)"),
                  ("Fake detected",  str(n_fake), "var(--red)"),
                  ("Real confirmed", str(n_real), "var(--green)"),
                  ("Fake rate", f"{round(n_fake/total*100)}%" if total else "—", "var(--amber)"),
                ]
              ])}
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("View full history →", use_container_width=True):
                st.session_state.page = "History"
                st.rerun()

        # New analysis reset
        if st.session_state.last_result:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("◎  New Analysis", use_container_width=True):
                st.session_state.analyze_text = ""
                st.session_state.last_result  = None
                st.rerun()



# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — MODEL INFORMATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Information":
    info = mdl.MODEL_INFO
    topbar("Model Information", "Architecture, training data and performance of the FakeGuard pipeline")

    h1,h2,h3,h4 = st.columns(4, gap="small")
    kpi(h1, info["accuracy"],  "Accuracy",        "Held-out test split",    "◎",  "green")
    kpi(h2, info["algorithm"], "Algorithm",        "Classifier type",        "◈",  "blue")
    kpi(h3, "50k",             "TF-IDF Features", "Unigrams + bigrams",     "⊞",  "amber")
    kpi(h4, "72k+",            "Training Samples","Labelled articles",      "◉",  "purple")

    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2, gap="large")

    with col_a:
        st.markdown('<p class="sh">Pipeline Steps</p>', unsafe_allow_html=True)
        for s, t, b in [
            ("①","Text Vectorisation",
             "Each article is converted to a 50k-feature TF-IDF vector capturing word and bigram "
             "frequencies, while down-weighting terms common across the whole corpus (IDF)."),
            ("②","Logistic Regression",
             "The TF-IDF vector is scored by a Logistic Regression classifier trained with balanced "
             "class weights, producing P(FAKE) — the raw probability of misinformation."),
            ("③","Decision + Confidence",
             "If P(FAKE) > 0.50 the article is flagged FAKE. The confidence score and feature "
             "importance values are extracted directly from model coefficients × TF-IDF weights."),
        ]:
            st.markdown(f"""
            <div class="iblock">
              <h4>{s}  {t}</h4><p>{b}</p>
            </div>""", unsafe_allow_html=True)

    with col_b:
        st.markdown('<p class="sh">Dataset &amp; Limitations</p>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="iblock">
          <h4>◉  Training Dataset</h4>
          <p>{info["dataset"]}</p>
        </div>
        <div class="iblock warn">
          <h4>⚠  Known Limitations</h4>
          <p>{info["limitations"]}</p>
        </div>""", unsafe_allow_html=True)

        # Accuracy visual
        st.markdown("""
        <div style="background:var(--green-bg);border:1px solid var(--green-bd);
                    border-radius:var(--r-lg);padding:1.05rem 1.4rem;
                    box-shadow:0 0 22px var(--green-glow);">
          <p style="font-size:.67rem;font-weight:700;text-transform:uppercase;
                    letter-spacing:.1em;color:var(--green);margin:0 0 .5rem;">
            Test Set Accuracy
          </p>
          <div class="btrack">
            <div class="bfill" style="width:97%;background:var(--green);
                 box-shadow:0 0 10px var(--green-glow);"></div>
          </div>
          <div style="display:flex;justify-content:space-between;
                      align-items:center;margin-top:.4rem;">
            <span style="font-size:.74rem;color:var(--t2);">0%</span>
            <span style="font-family:'JetBrains Mono',monospace;font-size:1.45rem;
                         font-weight:700;color:var(--green);
                         text-shadow:0 0 16px var(--green-glow);">~97%</span>
            <span style="font-size:.74rem;color:var(--t2);">100%</span>
          </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<p class="sh">Retrain Model</p>', unsafe_allow_html=True)
        st.markdown("""
        <p style="font-size:.8rem;color:var(--t2);margin-bottom:.9rem;line-height:1.65;">
          Retrain using the built-in synthetic corpus, or supply your own labelled CSV:<br>
          <code style="background:var(--bg4);color:var(--green);
                        padding:.15rem .5rem;border-radius:5px;font-size:.75rem;">
            python train.py --csv data.csv
          </code>
        </p>""", unsafe_allow_html=True)
        if st.button("⟳  Retrain Model Now", use_container_width=True):
            with st.spinner("Training — please wait (~10 s)…"):
                subprocess.run([sys.executable, os.path.join(_DIR,"train.py")], check=True)
            st.cache_resource.clear()
            st.success("✅  Model retrained and reloaded successfully.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — HISTORY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "History":
    records = db.fetch_history(200)
    topbar("Analysis History", f"{len(records)} records stored in your local database")

    if not records:
        st.markdown("""
        <div class="card" style="text-align:center;padding:4rem 2rem;">
          <p style="font-family:'JetBrains Mono',monospace;font-size:2rem;
                    color:var(--t3);margin:0 0 .6rem;opacity:.4;">[ ]</p>
          <p style="font-size:.96rem;font-weight:700;color:var(--t0);margin:0 0 .3rem;">
            No history yet
          </p>
          <p style="font-size:.84rem;color:var(--t2);margin:0;">
            Analyze your first article to see results here.
          </p>
        </div>""", unsafe_allow_html=True)
    else:
        total  = len(records)
        n_fake = sum(1 for r in records if r["prediction"] == "FAKE")
        n_real = total - n_fake

        k1,k2,k3,k4 = st.columns(4, gap="small")
        kpi(k1, str(total),  "Total",         "All time",          "◉", "blue")
        kpi(k2, str(n_fake), "Fake",          "Misinformation",    "✕", "red")
        kpi(k3, str(n_real), "Real",          "Verified",          "✓", "green")
        kpi(k4, f"{round(n_fake/total*100)}%" if total else "—",
            "Fake Rate", "Detection ratio", "◈", "amber")

        st.markdown("<br>", unsafe_allow_html=True)

        # Filter + sort controls
        fc, sc, _ = st.columns([1, 1, 3])
        with fc:
            filt = st.selectbox("Verdict", ["All","FAKE","REAL"],
                                label_visibility="visible")
        with sc:
            sort = st.selectbox("Sort by", ["Newest first","Oldest first","Confidence ↓","Confidence ↑"],
                                label_visibility="visible")

        filtered = [r for r in records if filt == "All" or r["prediction"] == filt]
        if sort == "Oldest first":
            filtered = list(reversed(filtered))
        elif sort == "Confidence ↓":
            filtered.sort(key=lambda x: x["confidence"], reverse=True)
        elif sort == "Confidence ↑":
            filtered.sort(key=lambda x: x["confidence"])

        st.markdown(
            f"<p style='font-size:.73rem;color:var(--t3);margin-bottom:.7rem;"
            f"font-family:JetBrains Mono,monospace;'>"
            f"SHOWING {len(filtered)} / {total} RECORDS</p>",
            unsafe_allow_html=True,
        )

        # Table view for large screens
        rows_html = ""
        for rec in filtered:
            fake = rec["prediction"] == "FAKE"
            cls  = "fake" if fake else "real"
            pct  = round(rec["confidence"] * 100, 1)
            prev = rec["news_text"][:150] + ("…" if len(rec["news_text"]) > 150 else "")
            bar_c = "var(--red)" if fake else "var(--green)"
            conf_cell = (
                f'<div style="display:flex;align-items:center;gap:.5rem;">'
                f'<div style="flex:1;background:var(--bg4);border-radius:999px;'
                f'height:5px;overflow:hidden;">'
                f'<div style="height:100%;border-radius:999px;width:{pct}%;'
                f'background:{bar_c};"></div></div>'
                f'<span style="font-family:JetBrains Mono,monospace;font-size:.72rem;'
                f'color:{bar_c};min-width:38px;">{pct}%</span></div>'
            )
            rows_html += (
                f"<tr>"
                f"<td style='font-family:JetBrains Mono,monospace;font-size:.7rem;"
                f"color:var(--t3);white-space:nowrap;'>{rec['analyzed_at']}</td>"
                f"<td><span class='badge {cls}'>{rec['prediction']}</span></td>"
                f"<td style='max-width:480px;color:var(--t1);'>{prev}</td>"
                f"<td style='min-width:140px;'>{conf_cell}</td>"
                f"</tr>"
            )

        st.markdown(f"""
        <div class="card" style="padding:0;overflow:hidden;">
          <table class="htable">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>Verdict</th>
                <th>Article Preview</th>
                <th>Confidence</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        _, clr_col = st.columns([5, 1])
        with clr_col:
            if st.button("✕  Clear All", use_container_width=True):
                db.delete_all_history()
                st.success("History cleared.")
                st.rerun()