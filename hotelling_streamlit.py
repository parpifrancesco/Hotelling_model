"""
Hotelling Spaziale – App Streamlit
===================================
Avvio locale:    streamlit run hotelling_streamlit.py
Deploy gratuito: https://streamlit.io/cloud  (basta un repo GitHub)

Dipendenze:  pip install streamlit matplotlib numpy
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import streamlit as st

# ═══════════════════════════════════════════════════
# CONFIG PAGINA
# ═══════════════════════════════════════════════════
st.set_page_config(
    page_title="Modello di Hotelling Spaziale",
    page_icon="🏪",
    layout="wide",
)

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&display=swap');
  html, body, [class*="css"] { font-family: 'IBM Plex Mono', monospace; }
  .stSlider > div > div > div { background: #1e3050 !important; }
  .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
  h1 { font-size: 1.15rem !important; letter-spacing: 1px; }
  h3 { font-size: 0.85rem !important; letter-spacing: 2px; color: #8899bb !important; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════
# FUNZIONI DEL MODELLO
# ═══════════════════════════════════════════════════

def me_lineare(x1, x2, p1, p2, t):
    return (p2 - p1 + t * (x1 + x2)) / (2 * t)

def prezzi_lineare(x1, x2, t):
    s = (x1 + x2 - 1) / 3
    return max(t * (1 + s), 0), max(t * (1 - s), 0)

def check_no_dev(x1, x2):
    s = (x1 + x2 - 1) / 3
    ok3 = (1 + s)**2 >= (4/3) * (2 + x1 - 2*x2)
    ok4 = (1 - s)**2 >= (4/3) * (1 + 2*x1 - x2)
    return ok3 and ok4

def profitti_lineare(x1, x2, t):
    if not check_no_dev(x1, x2): return 0.0, 0.0
    s = (x1 + x2 - 1) / 3
    return max((t/2)*(1+s)**2, 0), max((t/2)*(1-s)**2, 0)

def grad_lineare(x1, x2, t):
    s = (x1 + x2 - 1) / 3
    return (t/3)*(1+s), -(t/3)*(1-s)

def mh_quadratico(x1, x2, p1, p2, t):
    den = 2*t*(x1 - x2)
    if abs(den) < 1e-9: return (x1+x2)/2
    return (p1 - p2 + t*(x1**2 - x2**2)) / den

def prezzi_quadratico(x1, x2, t):
    g = x2 - x1
    if g <= 1e-9: return 0.0, 0.0
    return max(t*(2+x1+x2)*g/3, 0), max(t*(4-x1-x2)*g/3, 0)

def profitti_quadratico(x1, x2, t):
    g = x2 - x1
    if g <= 1e-9: return 0.0, 0.0
    return max(t*(2+x1+x2)**2*g/18, 0), max(t*(4-x1-x2)**2*g/18, 0)

def grad_quadratico(x1, x2, t):
    g = x2 - x1
    if g <= 1e-9: return 0.0, 0.0
    return t*(2+x1+x2)*(x2-3*x1-2)/18, t*(4-x1-x2)*(4+x1-3*x2)/18

# ═══════════════════════════════════════════════════
# COLORI
# ═══════════════════════════════════════════════════
COL_IMP1  = '#FF6B6B'
COL_IMP2  = '#4ECDC4'
COL_CONS  = '#FFE66D'
COL_EQUIL = '#34d399'
BG        = '#0d1b2a'
GRID      = '#1e3050'
TEXT      = '#c8d8e8'
plt.rcParams.update({
    'axes.facecolor':   BG,
    'figure.facecolor': '#080f1a',
    'axes.edgecolor':   GRID,
    'axes.labelcolor':  TEXT,
    'xtick.color':      TEXT,
    'ytick.color':      TEXT,
    'grid.color':       GRID,
    'text.color':       TEXT,
})

# ═══════════════════════════════════════════════════
# SIDEBAR – CONTROLLI
# ═══════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🔀 MODELLO")
    modello = st.radio(
        " ",
        ["⬡  Quadratico – AGT (1979)", "⬟  Lineare – Hotelling (1929)"],
        label_visibility="collapsed"
    )
    is_lin = "Lineare" in modello

    st.markdown("---")
    st.markdown("### ⚙️ PARAMETRI")
    t  = st.slider("t  (costo trasporto)", 0.1, 5.0, 1.0, 0.05)
    x1 = st.slider("x₁  (collocazione impresa 1)", 0.0, 0.94, 0.25, 0.01)
    x2 = st.slider("x₂  (collocazione impresa 2)", 0.06, 1.0, 0.75, 0.01)

    # Forza gap minimo
    MIN_GAP = 0.05
    if x2 - x1 < MIN_GAP:
        x2 = min(x1 + MIN_GAP, 1.0)

    st.markdown("---")
    st.markdown("### 📍 PRESET")
    col1, col2 = st.columns(2)
    if col1.button("Equilibrio"): x1, x2 = 0.001, 0.999
    if col2.button("Vicine"):     x1, x2 = 0.35, 0.65
    col3, col4 = st.columns(2)
    if col3.button("Simmetriche"): x1, x2 = 0.2, 0.8
    if col4.button("Reset"):       x1, x2, t = 0.25, 0.75, 1.0

# ═══════════════════════════════════════════════════
# CALCOLI
# ═══════════════════════════════════════════════════
if is_lin:
    p1, p2   = prezzi_lineare(x1, x2, t)
    pi1, pi2 = profitti_lineare(x1, x2, t)
    g1, g2   = grad_lineare(x1, x2, t)
    valido   = check_no_dev(x1, x2)
    m_ind    = me_lineare(x1, x2, p1, p2, t)
    m_sym    = 'mₑ'
    acc_col  = '#FF9F43'
else:
    p1, p2   = prezzi_quadratico(x1, x2, t)
    pi1, pi2 = profitti_quadratico(x1, x2, t)
    g1, g2   = grad_quadratico(x1, x2, t)
    valido   = True
    m_ind    = mh_quadratico(x1, x2, p1, p2, t)
    m_sym    = 'mₕ'
    acc_col  = '#54A0FF'

m_ind = float(np.clip(m_ind, 0, 1))
gap   = x2 - x1

# ═══════════════════════════════════════════════════
# TITOLO
# ═══════════════════════════════════════════════════
label = ("Modello di d'Aspremont, Gabszewicz & Thisse (1979)  –  Costi Quadratici  –  **Massima Differenziazione**"
         if not is_lin else
         "Modello di Hotelling (1929)  –  Costi Lineari  –  **Minima Differenziazione**")
st.markdown(f"## 🏪 {label}")

# Metrics
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("x₂ − x₁", f"{gap:.3f}", help="Differenziazione tra le imprese")
c2.metric("p₁*", f"{p1:.3f}", help="Prezzo di equilibrio impresa 1")
c3.metric("p₂*", f"{p2:.3f}", help="Prezzo di equilibrio impresa 2")
c4.metric(m_sym, f"{m_ind:.3f}", help="Consumatore indifferente")
c5.metric("π₁", f"{pi1:.4f}", help="Profitto impresa 1")
c6.metric("π₂", f"{pi2:.4f}", help="Profitto impresa 2")

if not valido:
    st.warning("⚠️  Le imprese sono troppo vicine: l'equilibrio con prezzi positivi **non esiste** → p₁* = p₂* = 0")
if x1 < 0.02 and x2 > 0.98:
    st.success(f"✅  **Equilibrio Perfetto nei Sottogiochi**: x₁*=0, x₂*=1  |  p₁*=p₂*={t:.3f}  |  π₁*=π₂*={t/2:.3f}")

st.divider()

# ═══════════════════════════════════════════════════
# FIGURA PRINCIPALE
# ═══════════════════════════════════════════════════
fig = plt.figure(figsize=(16, 8), facecolor='#080f1a')
gs  = fig.add_gridspec(2, 3, top=0.92, bottom=0.08,
                        left=0.05, right=0.97,
                        hspace=0.52, wspace=0.32)

ax_via   = fig.add_subplot(gs[0, :])
ax_pi1   = fig.add_subplot(gs[1, 0])
ax_pi2   = fig.add_subplot(gs[1, 1])
ax_prez  = fig.add_subplot(gs[1, 2])

# ── VIA CENTRALE ─────────────────────────────────
ax_via.set_xlim(-0.05, 1.05)
ax_via.set_ylim(-0.6, 0.9)
ax_via.set_facecolor(BG)
ax_via.tick_params(left=False, labelleft=False)
ax_via.grid(axis='x', color=GRID, alpha=0.35)
ax_via.spines[['top','right','left']].set_visible(False)

title_via = ("La Via Centrale  [0,1]   —   costo: t·|d|"
             if is_lin else
             "La Via Centrale  [0,1]   —   costo: t·d²")
ax_via.set_title(title_via, color=TEXT, fontsize=10, pad=6)

ax_via.axhline(0, color='#2d4a6e', linewidth=5, zorder=1)
ax_via.text(-0.04, 0.06, '0', ha='center', color=TEXT, fontsize=10)
ax_via.text( 1.04, 0.06, '1', ha='center', color=TEXT, fontsize=10)

# Segmenti mercato
ax_via.plot([0, m_ind],   [0, 0], color=COL_IMP1, linewidth=8, alpha=0.18, zorder=2)
ax_via.plot([m_ind, 1.0], [0, 0], color=COL_IMP2, linewidth=8, alpha=0.18, zorder=2)

# Imprese
ax_via.plot([x1], [0], 'o', color=COL_IMP1, ms=24, zorder=5,
            markeredgecolor='white', markeredgewidth=1.5,
            markerfacecolor=COL_IMP1)
ax_via.plot([x2], [0], 'o', color=COL_IMP2, ms=24, zorder=5,
            markeredgecolor='white', markeredgewidth=1.5)
ax_via.text(x1, 0.25, f'Imp.1\nx₁={x1:.2f}\np₁*={p1:.3f}\nπ₁={pi1:.3f}',
            ha='center', color=COL_IMP1, fontsize=8, fontweight='bold')
ax_via.text(x2, 0.25, f'Imp.2\nx₂={x2:.2f}\np₂*={p2:.3f}\nπ₂={pi2:.3f}',
            ha='center', color=COL_IMP2, fontsize=8, fontweight='bold')

# Consumatore indifferente
ax_via.plot([m_ind], [0], '^', color=COL_CONS, ms=16, zorder=6,
            markeredgecolor='white', markeredgewidth=1)
ax_via.text(m_ind, -0.22, f'{m_sym}={m_ind:.3f}', ha='center',
            color=COL_CONS, fontsize=9)

# Frecce incentivo
absmax = max(abs(g1), abs(g2), 0.001)
AMAX = 0.18
g1v = float(np.clip(g1/absmax*AMAX, -AMAX, AMAX))
g2v = float(np.clip(g2/absmax*AMAX, -AMAX, AMAX))
if abs(g1v) > 0.005:
    ax_via.annotate('', xy=(x1+g1v, -0.42), xytext=(x1, -0.42),
                    arrowprops=dict(arrowstyle='->', color=COL_IMP1, lw=2.5))
if abs(g2v) > 0.005:
    ax_via.annotate('', xy=(x2+g2v, -0.42), xytext=(x2, -0.42),
                    arrowprops=dict(arrowstyle='->', color=COL_IMP2, lw=2.5))

# Incentivo testo
if is_lin:
    msg = f'∂π₁/∂x₁={g1:.3f}>0 → Imp.1 si avvicina (↑x₁)   |   ∂π₂/∂x₂={g2:.3f}<0 → Imp.2 si avvicina (↓x₂)'
    mc  = '#FB923C'
else:
    msg = f'∂π₁/∂x₁={g1:.3f}<0 → Imp.1 si allontana (↓x₁)   |   ∂π₂/∂x₂={g2:.3f}>0 → Imp.2 si allontana (↑x₂)'
    mc  = COL_EQUIL
ax_via.text(0.5, -0.54, msg, ha='center', color=mc, fontsize=8,
            transform=ax_via.transAxes, style='italic')

# ── π1 vs x1 ────────────────────────────────────
x1_arr = np.linspace(0, x2 - MIN_GAP, 300)
pi1_arr = [profitti_lineare(xv, x2, t)[0] if is_lin
           else profitti_quadratico(xv, x2, t)[0] for xv in x1_arr]

ax_pi1.plot(x1_arr, pi1_arr, color=COL_IMP1, linewidth=2)
ax_pi1.fill_between(x1_arr, pi1_arr, alpha=0.08, color=COL_IMP1)
ax_pi1.scatter([x1], [pi1], color=COL_IMP1, s=70, zorder=5,
               edgecolors='white', linewidths=1.5)
equil_x1 = 0 if not is_lin else x2 - MIN_GAP
ax_pi1.axvline(equil_x1, color=COL_EQUIL, linestyle='--', linewidth=1.3, alpha=0.75)
ax_pi1.set_xlabel('x₁', color=TEXT, fontsize=9)
ax_pi1.set_ylabel('π₁', color=TEXT, fontsize=9)
ax_pi1.set_title('π₁  vs  x₁  (x₂ fisso)', color=TEXT, fontsize=9)
ax_pi1.grid(color=GRID, alpha=0.45)

# ── π2 vs x2 ────────────────────────────────────
x2_arr = np.linspace(x1 + MIN_GAP, 1.0, 300)
pi2_arr = [profitti_lineare(x1, xv, t)[1] if is_lin
           else profitti_quadratico(x1, xv, t)[1] for xv in x2_arr]

ax_pi2.plot(x2_arr, pi2_arr, color=COL_IMP2, linewidth=2)
ax_pi2.fill_between(x2_arr, pi2_arr, alpha=0.08, color=COL_IMP2)
ax_pi2.scatter([x2], [pi2], color=COL_IMP2, s=70, zorder=5,
               edgecolors='white', linewidths=1.5)
equil_x2 = 1 if not is_lin else x1 + MIN_GAP
ax_pi2.axvline(equil_x2, color=COL_EQUIL, linestyle='--', linewidth=1.3, alpha=0.75)
ax_pi2.set_xlabel('x₂', color=TEXT, fontsize=9)
ax_pi2.set_ylabel('π₂', color=TEXT, fontsize=9)
ax_pi2.set_title('π₂  vs  x₂  (x₁ fisso)', color=TEXT, fontsize=9)
ax_pi2.grid(color=GRID, alpha=0.45)

# ── Prezzi vs gap (simmetrico) ─────────────────
d_arr = np.linspace(0.02, 1.0, 300)
p1_plot, p2_plot = [], []
for d in d_arr:
    x1s, x2s = (1-d)/2, (1+d)/2
    a, b = (prezzi_lineare(x1s, x2s, t) if is_lin
            else prezzi_quadratico(x1s, x2s, t))
    p1_plot.append(a); p2_plot.append(b)

ax_prez.plot(d_arr, p1_plot, color=COL_IMP1, linewidth=2, label='p₁*')
ax_prez.plot(d_arr, p2_plot, color=COL_IMP2, linewidth=2, linestyle='--', label='p₂*')
ax_prez.scatter([gap], [p1], color=COL_IMP1, s=70, zorder=5, edgecolors='white', linewidths=1.5)
ax_prez.scatter([gap], [p2], color=COL_IMP2, s=70, zorder=5, edgecolors='white', linewidths=1.5)
ax_prez.legend(fontsize=8, facecolor=BG, edgecolor=GRID)
ax_prez.set_xlabel('x₂ − x₁  (differenziazione)', color=TEXT, fontsize=9)
ax_prez.set_ylabel('Prezzo  p*', color=TEXT, fontsize=9)
ax_prez.set_title('Prezzi p₁*, p₂*  vs  gap  (simmetrico)', color=TEXT, fontsize=9)
ax_prez.grid(color=GRID, alpha=0.45)
ax_prez.set_xlim(0, 1.02)

st.pyplot(fig, use_container_width=True)
plt.close(fig)

# ═══════════════════════════════════════════════════
# NOTE TEORICHE
# ═══════════════════════════════════════════════════
st.divider()
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("""
**Hotelling (1929) — Costi Lineari**
- Consumatore indifferente: $m_e = \\frac{p_2-p_1+t(x_1+x_2)}{2t}$
- Prezzi: $p_1^* = t\\left(1+\\frac{x_1+x_2-1}{3}\\right)$, &nbsp; $p_2^* = t\\left(1-\\frac{x_1+x_2-1}{3}\\right)$
- $\\partial\\pi_1/\\partial x_1 > 0$ e $\\partial\\pi_2/\\partial x_2 < 0$ → **Minima Differenziazione**
- L'equilibrio con $p>0$ esiste solo se le imprese non sono troppo vicine
""")
with col_b:
    st.markdown("""
**AGT (1979) — Costi Quadratici**
- Consumatore indifferente: $m_h = \\frac{p_1-p_2+t(x_1^2-x_2^2)}{2t(x_1-x_2)}$
- Prezzi: $p_1^* = \\frac{t(2+x_1+x_2)(x_2-x_1)}{3}$, &nbsp; $p_2^* = \\frac{t(4-x_1-x_2)(x_2-x_1)}{3}$
- $\\partial\\pi_1/\\partial x_1 < 0$ e $\\partial\\pi_2/\\partial x_2 > 0$ → **Massima Differenziazione**
- Equilibrio: $x_1^*=0$, $x_2^*=1$, $p_1^*=p_2^*=t$, $\\pi_1^*=\\pi_2^*=t/2$
""")
