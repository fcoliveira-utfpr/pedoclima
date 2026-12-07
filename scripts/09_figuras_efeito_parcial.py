"""Figuras da etapa 1: efeito parcial do clima, partição da variância e lavoura x sem correção.

Entrada: data/processed/efeito_parcial_*.csv (script 08). Saída: figuras/09–11.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pedoclima import figuras as fg
from pedoclima.config import caminho

fg.estilo()
p = caminho("processed")
ef = pd.read_csv(p / "efeito_parcial_efeitos.csv")
part = pd.read_csv(p / "efeito_parcial_particao_r2.csv")
lav = pd.read_csv(p / "efeito_parcial_lavoura.csv")

QUIM = {"ph_h2o": "pH em água", "v_pct": "V (%)", "al": "Al³⁺ (log)", "ctc": "CTC (log)",
        "carbono": "C orgânico (log)", "p": "P assimilável (log)"}
CLIM = {"Tmed_anual": "T média anual", "ETo_anual": "ETo anual", "P_anual": "P anual",
        "def_mm_z40": "DEF diário (z = 40 cm)", "exc_mm_z40": "EXC diário (z = 40 cm)",
        "sdii_mm": "Intensidade da chuva (SDII)", "veranicos_10d_ano": "Veranicos ≥ 10 d/ano",
        "freq_seca_spei12": "Freq. de seca (SPEI-12)", "r_spi3_oni": "Teleconexão SPI-3 × ONI"}
# Controle crescente -> azul cada vez mais escuro (mesma família, ordem explícita)
MODELOS = [("bruto", "Bruto", "#9dc8f7", "o"),
           ("+ argila", "+ argila", "#338ced", "s"),
           ("+ argila, material e uso", "+ argila, material de origem e uso", "#0e3d7e", "D")]

# 9. Forest plot ------------------------------------------------------------------------------
fig, axs = plt.subplots(2, 3, figsize=(11, 7.5), sharex=True, sharey=True, layout="constrained")
ys = np.arange(len(CLIM))[::-1]
for ax, (y, rot) in zip(axs.flat, QUIM.items()):
    ax.axvline(0, color=fg.TEXTO_2, lw=0.8, zorder=1)
    for k, (m, _, cor, mk) in enumerate(MODELOS):
        s = ef[(ef.y == y) & (ef.modelo == m)].set_index("x").loc[list(CLIM)]
        yy = ys + (1 - k) * 0.24
        ax.hlines(yy, s.ic_inf, s.ic_sup, color=cor, lw=2, zorder=2)
        ax.scatter(s.beta, yy, color=cor, marker=mk, s=30, edgecolor="white", lw=0.8, zorder=3)
    ax.set_title(f"{rot}  (n = {s.n.iat[0]})", fontsize=9)
    ax.grid(axis="y", visible=False)
for ax in axs[:, 0]:
    ax.set_yticks(ys, list(CLIM.values()))
for ax in axs[-1]:
    ax.set_xlabel("Efeito padronizado (DP de y por DP do clima)")
alcas = [plt.Line2D([], [], color=c, marker=mk, lw=2, ms=6, mec="white") for _, _, c, mk in MODELOS]
fig.legend(alcas, [r for _, r, _, _ in MODELOS], loc="outside lower center", ncol=3)
fig.suptitle("Efeito do clima na química do solo (0–20 cm) antes e depois dos controles — "
             "IC 95 %, erros agrupados por levantamento", x=0.01, ha="left", fontsize=11,
             fontweight="bold")
fg.salvar(fig, "09_efeito_parcial_clima")

# 10. Partição da variância ----------------------------------------------------------------
part = part.set_index("y").loc[list(QUIM)]
SEG = [("so_clima", "Só clima", fg.COR_1), ("compartilhada", "Compartilhada", "#b3b3b3"),
       ("so_controle", "Só controles (argila, material, uso)", fg.COR_2)]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.set_axisbelow(True)
yb = np.arange(len(part))[::-1]
esq = np.zeros(len(part))
for col, rot, cor in SEG:
    v = part[col].clip(lower=0).to_numpy()
    ax.barh(yb, v, left=esq, height=0.62, color=cor, edgecolor="white", lw=2, label=rot)
    for yi, e, w in zip(yb, esq, v):
        if w >= 0.04:
            ax.text(e + w / 2, yi, f"{w:.0%}".replace("%", " %"), ha="center", va="center",
                    fontsize=7.5, color="white" if cor != "#b3b3b3" else fg.TEXTO)
    esq += v
for yi, t in zip(yb, part.r2_ambos):
    ax.text(t + 0.01, yi, f"R² = {t:.2f}".replace(".", ","), va="center", fontsize=7.5,
            color=fg.TEXTO_2)
ax.set_yticks(yb, [QUIM[i] for i in part.index])
ax.set_xlim(0, 0.62)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("Variância explicada (R² ajustado)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=3, fontsize=8)
ax.set_title("Partição da variância: 9 variáveis climáticas vs. controles")
fg.salvar(fig, "10_particao_variancia")

# 11. Lavoura x solos sem correção --------------------------------------------------------
X = {"def_mm_z40": "DEF diário z40", "ETo_anual": "ETo anual", "exc_mm_z40": "EXC diário z40"}
Y = ["ph_h2o", "v_pct", "al"]
fig, axs = plt.subplots(1, 3, figsize=(10, 2.9), sharex=True, sharey=True, layout="constrained")
yx = np.arange(len(X))[::-1]
for ax, y in zip(axs, Y):
    s = lav[lav.y == y].set_index("x").loc[list(X)]
    ax.axvline(0, color=fg.TEXTO_2, lw=0.8)
    ax.hlines(yx, s.beta_sem_lavoura, s.beta_lavoura, color=fg.GRADE, lw=3, zorder=1)
    ax.scatter(s.beta_sem_lavoura, yx, s=55, color=fg.COR_1, edgecolor="white", zorder=2,
               label="Nativa, pastagem, reflorestamento")
    ax.scatter(s.beta_lavoura, yx, s=55, color=fg.COR_2, marker="s", edgecolor="white", zorder=2,
               label="Lavoura")
    for yi, pv in zip(yx, s.p_interacao):
        if pv < 0.05:
            rot_p = "p < 0,001" if pv < 0.001 else f"p = {pv:.3f}".replace(".", ",")
            ax.text(0.98, yi - 0.2, rot_p, transform=ax.get_yaxis_transform(),
                    ha="right", va="top", fontsize=7, color=fg.TEXTO_2)
    ax.set_ylim(-0.65, len(X) - 0.5)
    ax.set_title(QUIM[y], fontsize=9)
    ax.set_xlabel("Efeito padronizado")
    ax.grid(axis="y", visible=False)
axs[0].set_yticks(yx, list(X.values()))
alcas, rots = axs[0].get_legend_handles_labels()
fig.legend(alcas, rots, loc="outside lower center", ncol=2)
fig.suptitle("Efeito do clima por uso do solo (controlando argila e material de origem; "
             "p = teste da interação)", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
fg.salvar(fig, "11_efeito_clima_por_uso")

print("Figuras 09–11 salvas em", caminho("figuras"))
