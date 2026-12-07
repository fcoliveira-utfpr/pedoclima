"""Figuras exploratórias: mapas dos pontos e atributos, correlações e relação clima x química.

Entrada: saídas dos scripts 02 e 03 (data/interim). Saída: figuras/*.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pedoclima import figuras as fg
from pedoclima.config import caminho

fg.estilo()
d = caminho("interim")
solo = pd.read_parquet(d / "bdsolos_sul_0_20cm.parquet")
clima = pd.read_parquet(d / "clima_awc_pontos.parquet")
bh = pd.read_parquet(d / "balanco_hidrico_pontos.parquet")

meses = [f"{m:02d}" for m in range(1, 13)]
clima["P_anual"] = clima[[f"P_{m}" for m in meses]].sum(axis=1)
clima["ETo_anual"] = clima[[f"ETo_{m}" for m in meses]].sum(axis=1)
clima["Tmed_anual"] = clima[[f"Tmed_{m}" for m in meses]].mean(axis=1)
bh40 = bh[bh.z_cm == 40][["id_ponto", "def", "exc"]]
df = solo.merge(clima.drop(columns=["lon", "lat"]), on="id_ponto").merge(bh40, on="id_ponto")

# 1. Pontos por origem da coordenada --------------------------------------------------------
origem = df["coord_origem"].str.split(":").str[0].map(
    {"dms": "BDSolos (graus)", "utm": "BDSolos (UTM)", "soildata": "SoilData"})
fig, ax = plt.subplots(figsize=(5, 5.5))
fg.base_mapa(ax)
for (nome, cor, mk) in [("BDSolos (graus)", fg.COR_1, "o"), ("BDSolos (UTM)", fg.COR_2, "s"),
                        ("SoilData", "#00b894", "^")]:
    s = df[origem == nome]
    ax.scatter(s.lon, s.lat, s=10, c=cor, marker=mk, edgecolor="white", lw=0.3,
               label=f"{nome} (n={len(s)})", zorder=2)
ax.legend(loc="lower right", title="Origem da coordenada", fontsize=8, title_fontsize=8)
ax.set_title(f"Perfis do BDSolos com dados de 0–20 cm (n={len(df)})")
fg.salvar(fig, "01_mapa_pontos_origem")

# 2. Mapas dos atributos químicos e do clima --------------------------------------------------
painel = [
    ("ph_h2o", "pH em água"), ("v_pct", "V (%)"), ("al", "Al³⁺ (cmolc/kg)"),
    ("ctc", "CTC (cmolc/kg)"), ("p", "P assimilável (mg/kg)"), ("carbono", "C orgânico (g/kg)"),
    ("P_anual", "Precipitação anual (mm)"), ("exc", "Excedente hídrico anual (mm)"),
    ("def", "Deficiência hídrica anual, z=40 cm (mm)"),
]
fig, axs = plt.subplots(3, 3, figsize=(11, 11), layout="constrained")
for ax, (col, rot) in zip(axs.flat, painel):
    s = df.dropna(subset=[col]).sort_values(col)
    vmin, vmax = np.nanpercentile(s[col], [2, 98])
    fg.base_mapa(ax)
    sc = ax.scatter(s.lon, s.lat, c=s[col], cmap=fg.SEQ, vmin=vmin, vmax=vmax, s=9,
                    edgecolor="#4d4d4d", lw=0.15, zorder=2)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
    cb.outline.set_visible(False)
    ax.set_title(f"{rot}  (n={len(s)})", fontsize=9)
fig.suptitle("Atributos químicos (0–20 cm) e clima nos perfis — escala cortada nos percentis 2–98",
             x=0.02, ha="left", fontsize=11, fontweight="bold")
fg.salvar(fig, "02_mapas_atributos_clima")

# 3. Heatmap de correlação de Spearman -------------------------------------------------------
vars_ = {
    "ph_h2o": "pH", "v_pct": "V%", "al": "Al³⁺", "m_pct": "m%", "ctc": "CTC", "sb": "SB",
    "p": "P", "carbono": "C org", "argila": "Argila", "areia": "Areia",
    "P_anual": "P anual", "ETo_anual": "ETo anual", "Tmed_anual": "T média", "exc": "EXC",
    "def": "DEF z40", "dta_mm_cm": "DTA",
}
r = df[list(vars_)].rename(columns=vars_).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7.5))
im = ax.imshow(r, cmap=fg.DIV, vmin=-1, vmax=1)
ax.set_xticks(range(len(r)), r.columns, rotation=90)
ax.set_yticks(range(len(r)), r.index)
ax.grid(False)
for i in range(len(r)):
    for j in range(len(r)):
        if i != j and abs(r.iat[i, j]) >= 0.3:
            ax.text(j, i, f"{r.iat[i, j]:.2f}".replace("0.", "."), ha="center", va="center",
                    fontsize=6.5, color="white" if abs(r.iat[i, j]) > 0.6 else fg.TEXTO)
cb = fig.colorbar(im, ax=ax, shrink=0.8)
cb.outline.set_visible(False)
cb.set_label("ρ de Spearman")
ax.axhline(9.5, color="white", lw=2)
ax.axvline(9.5, color="white", lw=2)
ax.set_title("Correlação entre química/textura (0–20 cm) e clima — valores exibidos se |ρ| ≥ 0,3")
fg.salvar(fig, "03_heatmap_correlacao_spearman")

# 4. Química x excedente hídrico (prévia da H1) ----------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True)
for ax, (col, rot) in zip(axs, [("v_pct", "V (%)"), ("al", "Al³⁺ (cmolc/kg)"), ("ph_h2o", "pH em água")]):
    s = df.dropna(subset=[col, "exc"])
    ax.scatter(s.exc, s[col], s=9, c=fg.COR_1, alpha=0.55, edgecolor="none")
    # mediana móvel por faixa de excedente
    faixas = pd.qcut(s.exc, 8, duplicates="drop")
    med = s.groupby(faixas, observed=True).agg(x=("exc", "median"), y=(col, "median"))
    ax.plot(med.x, med.y, color=fg.COR_2, lw=2, marker="o", ms=4, label="mediana por octil")
    rho = s[[col, "exc"]].corr(method="spearman").iat[0, 1]
    ax.set_title(f"{rot}   ρ = {rho:.2f}".replace(".", ","), fontsize=9)
    ax.set_xlabel("Excedente hídrico anual (mm)")
axs[0].legend(loc="upper right", fontsize=8)
fig.suptitle("Química do solo vs. excedente hídrico (normal 1991–2020, BR-DWGD)", x=0.02,
             ha="left", fontsize=11, fontweight="bold")
fg.salvar(fig, "04_quimica_vs_excedente")

# 5. Deficiência hídrica por profundidade radicular ------------------------------------------
fig, ax = plt.subplots(figsize=(6, 3.8))
zs = sorted(bh.z_cm.unique())
q = bh.groupby("z_cm")["def"].quantile([0.5, 0.75, 0.9]).unstack()
frac = bh.groupby("z_cm")["def"].apply(lambda x: (x > 0).mean())
for p, ls in [(0.9, "-"), (0.75, "--"), (0.5, ":")]:
    ax.plot(zs, q[p], color=fg.COR_1, ls=ls, lw=2, marker="o", ms=4, label=f"percentil {int(p*100)}")
ax.set_xlabel("Profundidade radicular z (cm)  —  CAD = DTA × z")
ax.set_ylabel("Deficiência hídrica anual (mm)")
ax.set_xticks(zs)
ax.legend()
ax.set_title(f"Deficiência anual por z — {frac.iloc[0]:.0%} dos pontos com DEF > 0".replace("%", " %"))
fg.salvar(fig, "05_deficiencia_por_profundidade")

print("Figuras salvas em", caminho("figuras"))
