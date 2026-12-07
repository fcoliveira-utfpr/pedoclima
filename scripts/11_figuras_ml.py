"""Figuras do XGBoost + SHAP: importância por bloco, desempenho na validação espacial e
curvas de dependência do clima.

Entrada: data/processed/ml_* (script 10). Saída: figuras/12–13.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pedoclima import figuras as fg
from pedoclima.config import caminho

fg.estilo()
p = caminho("processed")
imp = pd.read_csv(p / "ml_importancia_blocos.csv", index_col=0)
met = pd.read_csv(p / "ml_metricas.csv")

QUIM = {"ph_h2o": "pH em água", "v_pct": "V (%)", "al": "Al³⁺ (log)", "ctc": "CTC (log)",
        "carbono": "C orgânico (log)", "p": "P assimilável (log)"}
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # ordem fixa da paleta

# 12. Importância SHAP por bloco + desempenho fora da amostra ------------------------------
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.6, 1],
                              layout="constrained")
imp = imp.loc[list(QUIM)]
yb = np.arange(len(imp))[::-1]
esq = np.zeros(len(imp))
for (bloco, cor) in zip(imp.columns, CORES):
    v = imp[bloco].to_numpy()
    ax.barh(yb, v, left=esq, height=0.62, color=cor, edgecolor="white", lw=2, label=bloco)
    for yi, e, w in zip(yb, esq, v):
        if w >= 0.06:
            ax.text(e + w / 2, yi, f"{w:.0%}".replace("%", " %"), ha="center", va="center",
                    fontsize=7.5, color="white" if cor == CORES[0] else fg.TEXTO)
    esq += v
ax.set_yticks(yb, list(QUIM.values()))
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.set_xlabel("Participação na média de |SHAP|")
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
ax.set_title("Quanto cada bloco pesa nas previsões (XGBoost)")

SERIES = [("linear_r2", "espacial (blocos 1°)", "Linear, todas", fg.COR_1, "o"),
          ("xgb_r2", "espacial (blocos 1°)", "XGBoost, todas", fg.COR_2, "s"),
          ("linear_r2", "espacial, só clima", "Linear, só clima", "#9dc8f7", "o")]
ax2.axvline(0, color=fg.TEXTO_2, lw=0.8)
for k, (col, val, rot, cor, mk) in enumerate(SERIES):
    s = met[met.validacao == val].set_index("y").loc[list(QUIM), col]
    ax2.scatter(s, yb + (1 - k) * 0.22, color=cor, marker=mk, s=40, edgecolor="white",
                lw=0.8, label=rot, zorder=3)
ax2.set_yticks(yb, [])
ax2.set_xlim(-0.15, 0.7)
ax2.set_xlabel("R² na validação cruzada espacial")
ax2.grid(axis="y", visible=False)
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
ax2.set_title("Desempenho fora da amostra")
fg.salvar(fig, "12_importancia_shap_blocos")

# 13. Dependência SHAP: resposta parcial ao clima ---------------------------------------
X = {"ETo_anual": "ETo anual (mm)", "def_mm_z40": "DEF diário, z = 40 cm (mm/ano)"}
Y = ["ph_h2o", "v_pct", "al"]
fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), layout="constrained")
for j, y in enumerate(Y):
    d = pd.read_parquet(p / f"ml_shap_{y}.parquet")
    lav = d.uso_classe.eq("lavoura")
    for i, (x, rot) in enumerate(X.items()):
        ax = axs[i, j]
        ax.axhline(0, color=fg.TEXTO_2, lw=0.8)
        for m, cor, mk, nome in [(~lav, fg.COR_1, "o", "Sem lavoura"),
                                 (lav, fg.COR_2, "s", "Lavoura")]:
            ax.scatter(d.loc[m, f"x__{x}"], d.loc[m, f"shap__{x}"], s=10, c=cor, marker=mk,
                       alpha=0.6, edgecolor="none", label=nome)
        faixas = pd.qcut(d[f"x__{x}"], 10, duplicates="drop")
        med = d.groupby(faixas, observed=True).agg(a=(f"x__{x}", "median"), b=(f"shap__{x}", "median"))
        ax.plot(med.a, med.b, color=fg.TEXTO, lw=2, label="Mediana por decil")
        ax.set_xlabel(rot)
        if i == 0:
            ax.set_title(QUIM[y], fontsize=9)
        if j == 0:
            ax.set_ylabel("Contribuição SHAP\n(unidades de y)")
alcas, rots = axs[0, 0].get_legend_handles_labels()
fig.legend(alcas, rots, loc="outside lower center", ncol=3, markerscale=2)
fig.suptitle("Resposta parcial da química ao clima (SHAP do XGBoost)", x=0.01, ha="left",
             fontsize=11, fontweight="bold")
fg.salvar(fig, "13_dependencia_shap_clima")

print("Figuras 12–13 salvas em", caminho("figuras"))
