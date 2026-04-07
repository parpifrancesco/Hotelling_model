"""
Modello di Hotelling in Streamlit – Costi Lineari vs Costi Quadratici
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import warnings
warnings.filterwarnings('ignore')

# Configurazione della pagina Streamlit
st.set_page_config(page_title="Modello di Hotelling", layout="wide", page_icon="📈")

# =====================================================================
# 1. FUNZIONI MATEMATICHE (Mantenute identiche)
# =====================================================================

def me_lineare(x1, x2, p1, p2, t):
    return (p2 - p1 + t * (x1 + x2)) / (2.0 * t)

def prezzi_lineare(x1, x2, t):
    s = (x1 + x2 - 1.0) / 3.0
    p1 = t * (1.0 + s)
    p2 = t * (1.0 - s)
    return max(p1, 0.0), max(p2, 0.0)

def check_no_deviazione_lineare(x1, x2, t):
    s = (x1 + x2 - 1.0) / 3.0
    ok3 = (1.0 + s) ** 2 >= (4.0 / 3.0) * (2.0 + x1 - 2.0 * x2)
    ok4 = (1.0 - s) ** 2 >= (4.0 / 3.0) * (1.0 + 2.0 * x1 - x2)
    return ok3 and ok4

def profitti_lineare(x1, x2, t):
    if not check_no_deviazione_lineare(x1, x2, t):
        return 0.0, 0.0
    s = (x1 + x2 - 1.0) / 3.0
    pi1 = (t / 2.0) * (1.0 + s) ** 2
    pi2 = (t / 2.0) * (1.0 - s) ** 2
    return max(pi1, 0.0), max(pi2, 0.0)

def gradiente_lineare(x1, x2, t):
    s = (x1 + x2 - 1.0) / 3.0
    g1 =  (t / 3.0) * (1.0 + s)
    g2 = -(t / 3.0) * (1.0 - s)
    return g1, g2

def mh_quadratico(x1, x2, p1, p2, t):
    den = 2.0 * t * (x1 - x2)
    if abs(den) < 0.01:
        return (x1 + x2) / 2.0
    return (p1 - p2 + t * (x1 ** 2 - x2 ** 2)) / den

def prezzi_quadratico(x1, x2, t):
    gap = x2 - x1
    if gap <= 0.01:
        return 0.0, 0.0
    p1 = t * (2.0 + x1 + x2) * gap / 3.0
    p2 = t * (4.0 - x1 - x2) * gap / 3.0
    return max(p1, 0.0), max(p2, 0.0)

def profitti_quadratico(x1, x2, t):
    gap = x2 - x1
    if gap <= 0.01:
        return 0.0, 0.0
    pi1 = t * (2.0 + x1 + x2) ** 2 * gap / 18.0
    pi2 = t * (4.0 - x1 - x2) ** 2 * gap / 18.0
    return max(pi1, 0.0), max(pi2, 0.0)

def gradiente_quadratico(x1, x2, t):
    gap = x2 - x1
    if gap <= 0.01:
        return 0.0, 0.0
    g1 = t * (2.0 + x1 + x2) * (x2 - 3.0 * x1 - 2.0) / 18.0
    g2 = t * (4.0 - x1 - x2) * (4.0 + x1 - 3.0 * x2) / 18.0
    return g1, g2

# =====================================================================
# 2. GESTIONE STATO STREAMLIT (Per pulsanti e preset)
# =====================================================================

if 't_val' not in st.session_state: st.session_state.t_val = 1.0
if 'x1_val' not in st.session_state: st.session_state.x1_val = 0.25
if 'x2_val' not in st.session_state: st.session_state.x2_val = 0.75

def set_equilibrio():
    st.session_state.x1_val = 0.00
    st.session_state.x2_val = 1.00

def set_vicine():
    st.session_state.x1_val = 0.49
    st.session_state.x2_val = 0.51

def set_simmetriche():
    st.session_state.x1_val = 0.20
    st.session_state.x2_val = 0.80

def reset_base():
    st.session_state.t_val = 1.0
    st.session_state.x1_val = 0.25
    st.session_state.x2_val = 0.75

# =====================================================================
# 3. INTERFACCIA LATERALE (Sidebar)
# =====================================================================

with st.sidebar:
    st.title("⚙️ Parametri Modello")
    
    modello = st.radio(
        "Seleziona modello",
        ('Quadratico – AGT (1979)', 'Lineare – Hotelling (1929)'),
        index=0
    )
    is_quadratico = 'Quadratico' in modello
    modello_str = 'quadratico' if is_quadratico else 'lineare'

    st.divider()
    
    st.slider('Costo di trasporto (t)', 0.1, 5.0, key='t_val', step=0.1)
    
    # Forza x1 < x2 con gap minimo
    MIN_GAP = 0.01
    
    x1 = st.slider('Collocazione Impresa 1 (x₁)', 0.0, 1.0 - MIN_GAP, key='x1_val', step=0.01)
    
    # Adatta il minimo di x2 dinamicamente
    x2_min_allowed = min(x1 + MIN_GAP, 1.0)
    if st.session_state.x2_val < x2_min_allowed:
        st.session_state.x2_val = x2_min_allowed

    x2 = st.slider('Collocazione Impresa 2 (x₂)', x2_min_allowed, 1.0, key='x2_val', step=0.01)
    
    t = st.session_state.t_val

    st.divider()
    st.write("**Scenari Predefiniti**")
    st.button("🎯 Equilibrio (0, 1)", on_click=set_equilibrio, use_container_width=True)
    st.button("🤜🤛 Imprese vicine", on_click=set_vicine, use_container_width=True)
    st.button("⚖️ Simmetriche", on_click=set_simmetriche, use_container_width=True)
    st.button("🔄 Reset / Partenza", on_click=reset_base, use_container_width=True)

# =====================================================================
# 4. CALCOLI CORRENTI
# =====================================================================

gap = x2 - x1

if modello_str == 'lineare':
    p1, p2       = prezzi_lineare(x1, x2, t)
    pi1, pi2     = profitti_lineare(x1, x2, t)
    g1, g2       = gradiente_lineare(x1, x2, t)
    valido       = check_no_deviazione_lineare(x1, x2, t)
    m_ind        = me_lineare(x1, x2, p1, p2, t)
    m_sym        = 'mₑ'
else:
    p1, p2       = prezzi_quadratico(x1, x2, t)
    pi1, pi2     = profitti_quadratico(x1, x2, t)
    g1, g2       = gradiente_quadratico(x1, x2, t)
    valido       = True
    m_ind        = mh_quadratico(x1, x2, p1, p2, t)
    m_sym        = 'mₕ'

m_ind = float(np.clip(m_ind, 0.0, 1.0))

# =====================================================================
# 5. HEADER PRINCIPALE E METRICHE
# =====================================================================

if modello_str == 'lineare':
    st.header("Modello di Hotelling (1929) – Costi LINEARI")
    st.subheader("Principio di MINIMA Differenziazione")
else:
    st.header("Modello di d'Aspremont, Gabszewicz e Thisse (1979) – Costi QUADRATICI")
    st.subheader("Principio di MASSIMA Differenziazione")

if not valido:
    st.error("⚠ **Le imprese sono troppo vicine:** l'equilibrio con prezzi positivi NON ESISTE (p₁* = p₂* = 0). Scatta la concorrenza alla Bertrand.")

# Box Metriche
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Prezzo p₁*", f"{p1:.3f}")
col2.metric("Prezzo p₂*", f"{p2:.3f}")
col3.metric("Profitto π₁*", f"{pi1:.3f}")
col4.metric("Profitto π₂*", f"{pi2:.3f}")
col5.metric(f"Consumatore {m_sym}", f"{m_ind:.3f}")

# =====================================================================
# 6. GENERAZIONE GRAFICI MATPLOTLIB (Stile e logica originali)
# =====================================================================

COL_IMP1  = '#FF6B6B'
COL_IMP2  = '#4ECDC4'
COL_CONS  = '#FFE66D'
COL_EQUIL = '#A8E6CF'
BG_DARK   = '#1a1a2e'
BG_PANEL  = '#16213e'
TEXT_COL  = '#e0e0e0'
GRID_COL  = '#2d3561'
COL_LIN   = '#FF9F43'
COL_QUAD  = '#54A0FF'

plt.rcParams.update({
    'axes.facecolor':   BG_PANEL,
    'axes.edgecolor':   GRID_COL,
    'axes.labelcolor':  TEXT_COL,
    'xtick.color':      TEXT_COL,
    'ytick.color':      TEXT_COL,
    'grid.color':       GRID_COL,
    'text.color':       TEXT_COL,
    'figure.facecolor': BG_DARK,
})

fig = plt.figure(figsize=(15, 8), facecolor=BG_DARK)
gs = fig.add_gridspec(2, 3, top=0.90, bottom=0.10, left=0.05, right=0.97, hspace=0.35, wspace=0.25)

ax_via    = fig.add_subplot(gs[0, :])
ax_pi1    = fig.add_subplot(gs[1, 0])
ax_pi2    = fig.add_subplot(gs[1, 1])
ax_prezzi = fig.add_subplot(gs[1, 2])

# --- Pannello Via Centrale ---
via_title = 'La Via Centrale  [0 , 1]   –   costo di trasporto:  t · |d|' if modello_str == 'lineare' else 'La Via Centrale  [0 , 1]   –   costo di trasporto:  t · d²'
ax_via.set_title(via_title, color=TEXT_COL, fontsize=11, pad=8)
ax_via.set_xlim(-0.05, 1.05)
ax_via.set_ylim(-0.6, 0.6)
ax_via.set_facecolor(BG_PANEL)
ax_via.set_xlabel('Posizione sul segmento  [0 , 1]', color=TEXT_COL, fontsize=10)
ax_via.tick_params(left=False, labelleft=False)
ax_via.grid(axis='x', color=GRID_COL, alpha=0.35)
ax_via.spines[['top', 'right', 'left']].set_visible(False)

# Disegna la strada e gli elementi
ax_via.axhline(0, color='#445577', linewidth=5, zorder=1)
ax_via.text(-0.04, 0.06, '0', ha='center', color=TEXT_COL, fontsize=10)
ax_via.text( 1.04, 0.06, '1', ha='center', color=TEXT_COL, fontsize=10)

ax_via.plot([0, m_ind], [0, 0], color=COL_IMP1, linewidth=8, alpha=0.3, zorder=2)
ax_via.plot([m_ind, 1.0], [0, 0], color=COL_IMP2, linewidth=8, alpha=0.3, zorder=2)

ax_via.plot([x1], [0], 'o', color=COL_IMP1, ms=26, zorder=5, markeredgecolor='white', markeredgewidth=1.5)
ax_via.plot([x2], [0], 'o', color=COL_IMP2, ms=26, zorder=5, markeredgecolor='white', markeredgewidth=1.5)
ax_via.plot([m_ind], [0], '^', color=COL_CONS, ms=16, zorder=6, markeredgecolor='white', markeredgewidth=1)

ax_via.text(x1, 0.20, f'Imp. 1\nx₁ = {x1:.2f}', ha='center', color=COL_IMP1, fontsize=10, fontweight='bold')
ax_via.text(x2, 0.20, f'Imp. 2\nx₂ = {x2:.2f}', ha='center', color=COL_IMP2, fontsize=10, fontweight='bold')
ax_via.text(m_ind, -0.22, f'{m_sym} = {m_ind:.3f}', ha='center', color=COL_CONS, fontsize=10)

# Frecce incentivo
SCALE = 0.14 / (abs(g1) + abs(g2) + 1e-6)
g1_v  = float(np.clip(g1 * SCALE, -0.22, 0.22))
g2_v  = float(np.clip(g2 * SCALE, -0.22, 0.22))
ax_via.add_patch(FancyArrowPatch((x1, -0.4), (x1 + g1_v, -0.4), arrowstyle='->', color=COL_IMP1, mutation_scale=20, linewidth=2.5, zorder=7))
ax_via.add_patch(FancyArrowPatch((x2, -0.4), (x2 + g2_v, -0.4), arrowstyle='->', color=COL_IMP2, mutation_scale=20, linewidth=2.5, zorder=7))

# --- Logica Pannelli Inferiori ---
col_grafico = COL_QUAD if modello_str == 'quadratico' else COL_LIN

# π1 vs x1
ax_pi1.set_title('Profitto π₁  vs  x₁   (dato x₂ fisso)', color=TEXT_COL, fontsize=10)
x1_arr = np.linspace(0.0, x2 - MIN_GAP, 100)
pi1_arr = [profitti_lineare(xv, x2, t)[0] if modello_str == 'lineare' else profitti_quadratico(xv, x2, t)[0] for xv in x1_arr]
ax_pi1.plot(x1_arr, pi1_arr, color=col_grafico, linewidth=2.2)
ax_pi1.plot([x1], [pi1], 'o', color=col_grafico, ms=9, markeredgecolor='white')
ax_pi1.set_xlim(0.0, x2)
ax_pi1.set_ylim(0.0, max(pi1_arr) * 1.18 + 1e-4 if pi1_arr else 1.0)
ax_pi1.grid(color=GRID_COL, alpha=0.45)
ax_pi1.set_xlabel('x₁ (collocazione imp. 1)')
ax_pi1.set_ylabel('Profitto π₁')

# π2 vs x2
ax_pi2.set_title('Profitto π₂  vs  x₂   (dato x₁ fisso)', color=TEXT_COL, fontsize=10)
x2_arr = np.linspace(x1 + MIN_GAP, 1.0, 100)
pi2_arr = [profitti_lineare(x1, xv, t)[1] if modello_str == 'lineare' else profitti_quadratico(x1, xv, t)[1] for xv in x2_arr]
ax_pi2.plot(x2_arr, pi2_arr, color=col_grafico, linewidth=2.2)
ax_pi2.plot([x2], [pi2], 'o', color=col_grafico, ms=9, markeredgecolor='white')
ax_pi2.set_xlim(x1, 1.0)
ax_pi2.set_ylim(0.0, max(pi2_arr) * 1.18 + 1e-4 if pi2_arr else 1.0)
ax_pi2.grid(color=GRID_COL, alpha=0.45)
ax_pi2.set_xlabel('x₂ (collocazione imp. 2)')
ax_pi2.set_ylabel('Profitto π₂')

# Prezzi vs differenziazione
ax_prezzi.set_title('Prezzi p₁*, p₂* vs  differenziazione (x₂−x₁)', color=TEXT_COL, fontsize=10)
d_arr = np.linspace(0.02, 1.0, 100)
p1_plot, p2_plot = [], []
for d in d_arr:
    x1s, x2s = (1.0 - d) / 2.0, (1.0 + d) / 2.0
    p1v, p2v = prezzi_lineare(x1s, x2s, t) if modello_str == 'lineare' else prezzi_quadratico(x1s, x2s, t)
    p1_plot.append(p1v); p2_plot.append(p2v)

ax_prezzi.plot(d_arr, p1_plot, color=COL_IMP1, linewidth=2.2, label='p₁*')
ax_prezzi.plot(d_arr, p2_plot, color=COL_IMP2, linewidth=2.2, linestyle='--', label='p₂*')
ax_prezzi.plot([gap], [p1], 'o', color=COL_IMP1, ms=9, markeredgecolor='white')
ax_prezzi.plot([gap], [p2], 'o', color=COL_IMP2, ms=9, markeredgecolor='white')
ax_prezzi.set_xlim(0.0, 1.02)
all_p = p1_plot + p2_plot
ax_prezzi.set_ylim(0.0, max(all_p) * 1.15 + 0.01 if all_p else 1.0)
ax_prezzi.legend(fontsize=9, facecolor=BG_PANEL, edgecolor=GRID_COL)
ax_prezzi.grid(color=GRID_COL, alpha=0.45)
ax_prezzi.set_xlabel('x₂ − x₁ (differenziazione)')
ax_prezzi.set_ylabel('Prezzo p*')

# Mostra il grafico Matplotlib in Streamlit
st.pyplot(fig)

# =====================================================================
# 7. INFORMAZIONI INFERIORI (Incentivi e definizioni)
# =====================================================================

st.divider()

is_equil = (x1 < 0.015 and x2 > 0.985)
if is_equil:
    st.success("✓ **Equilibrio Perfetto nei Sottogiochi:** x₁* = 0, x₂* = 1 | p₁* = p₂* = t | π₁* = π₂* = t/2")
else:
    if modello_str == 'quadratico':
        d1, d2 = ('←', '→')
    else:
        d1 = '→' if g1 > 0 else '←'
        d2 = '←' if g2 < 0 else '→'
    
    st.info(f"**Incentivo strategico attuale:** Impresa 1 spinge verso {d1} (∂π₁/∂x₁ = {g1:.3f}) | Impresa 2 spinge verso {d2} (∂π₂/∂x₂ = {g2:.3f})")

st.markdown("""
> **Note metodologiche:**
> * **Lineare (Hotelling 1929):** Principio di MINIMA differenziazione. Le imprese tendono ad avvicinarsi al centro finché l'equilibrio sui prezzi non collassa.
> * **Quadratico (AGT 1979):** Principio di MASSIMA differenziazione. Le imprese si posizionano agli estremi per ridurre la concorrenza sul prezzo.
""")
