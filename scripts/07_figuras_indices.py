"""Figuras dos índices climáticos (balanço diário, SPI/SPEI, veranicos, ENSO) vs química do solo."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pedoclima import figuras as fg
from pedoclima.config import caminho

fg.estilo()
d = caminho("interim")
solo = pd.read_parquet(d / "bdsolos_sul_0_20cm.parquet")
clima = pd.read_parquet(d / "clima_awc_pontos.parquet")
ind = pd.read_parquet(d / "indices_climaticos_pontos.parquet")
meses = [f"{m:02d}" for m in range(1, 13)]
clima["P_anual"] = clima[[f"P_{m}" for m in meses]].sum(axis=1)
clima["ETo_anual"] = clima[[f"ETo_{m}" for m in meses]].sum(axis=1)
df = solo.merge(clima[["id_ponto", "P_anual", "ETo_anual", "dta_mm_cm"]], on="id_ponto").merge(ind, on="id_ponto")

QUIM = {"ph_h2o": "pH", "v_pct": "V%", "al": "Al³⁺", "m_pct": "m%", "sb": "SB", "ctc": "CTC",
        "p": "P", "carbono": "C org"}
CLIM = {
    "P_anual": "P anual (normal)", "ETo_anual": "ETo anual (normal)",
    "exc_mm_z40": "EXC diário z40", "def_mm_z20": "DEF diário z20", "def_mm_z40": "DEF diário z40",
    "def_mm_z100": "DEF diário z100", "def_p90_mm_z40": "DEF p90 z40",
    "dias_isna_lt05_z40": "Dias ISNA<0,5 z40", "freq_seca_spi12": "Freq. seca SPI-12",
    "freq_seca_spei12": "Freq. seca SPEI-12", "veranicos_10d_ano": "Veranicos ≥10 d/ano",
    "veranico_max_medio_d": "Veranico máx. (d)", "dias_chuva_ano": "Dias de chuva/ano",
    "sdii_mm": "Intensidade (SDII)", "p95_dia_mm": "P95 diário", "cv_p_anual": "CV P anual",
    "p_anual_provavel75_mm": "P anual provável 75%", "r_spi3_oni": "r SPI-3 × ONI",
    "r_spi3_mei": "r SPI-3 × MEI", "oni_ano_coleta": "ONI no ano da coleta",
    "argila": "Argila (controle)",
}

# 6. Heatmap química x índices climáticos --------------------------------------------------
r = df[list(QUIM) + list(CLIM)].corr(method="spearman").loc[list(CLIM), list(QUIM)]
r.index, r.columns = list(CLIM.values()), list(QUIM.values())
fig, ax = plt.subplots(figsize=(7, 9))
im = ax.imshow(r, cmap=fg.DIV, vmin=-0.7, vmax=0.7, aspect="auto")
ax.set_xticks(range(r.shape[1]), r.columns)
ax.xaxis.tick_top()
ax.set_yticks(range(r.shape[0]), r.index)
ax.grid(False)
for i in range(r.shape[0]):
    for j in range(r.shape[1]):
        v = r.iat[i, j]
        ax.text(j, i, f"{v:+.2f}".replace(".", ","), ha="center", va="center", fontsize=7,
                color="white" if abs(v) > 0.45 else fg.TEXTO)
cb = fig.colorbar(im, ax=ax, shrink=0.5, pad=0.02)
cb.outline.set_visible(False)
cb.set_label("ρ de Spearman")
ax.set_title(f"Química (0–20 cm) × índices climáticos — n ≈ {len(df)} perfis", pad=28)
fg.salvar(fig, "06_heatmap_quimica_indices")

# 7. Mapas dos índices ---------------------------------------------------------------------
painel = [("def_mm_z40", "DEF diário médio, z = 40 cm (mm/ano)"),
          ("dias_isna_lt05_z40", "Dias/ano com ISNA < 0,5, z = 40 cm"),
          ("freq_seca_spei12", "Frequência de meses com SPEI-12 ≤ −1"),
          ("veranicos_10d_ano", "Veranicos ≥ 10 dias por ano"),
          ("sdii_mm", "Intensidade da chuva, SDII (mm/dia)"),
          ("r_spi3_oni", "Teleconexão ENSO: ρ(SPI-3, ONI)")]
fig, axs = plt.subplots(2, 3, figsize=(11, 7.6), layout="constrained")
for ax, (col, rot) in zip(axs.flat, painel):
    s = df.drop_duplicates("id_celula").dropna(subset=[col]).sort_values(col)
    vmin, vmax = np.nanpercentile(s[col], [2, 98])
    fg.base_mapa(ax)
    sc = ax.scatter(s.lon, s.lat, c=s[col], cmap=fg.SEQ, vmin=vmin, vmax=vmax, s=10,
                    edgecolor="#4d4d4d", lw=0.15, zorder=2)
    cb = fig.colorbar(sc, ax=ax, shrink=0.65, pad=0.01)
    cb.outline.set_visible(False)
    ax.set_title(rot, fontsize=9)
fig.suptitle("Índices climáticos a partir das séries diárias do BR-DWGD, 1991–2019 "
             f"({df['id_celula'].nunique()} células de 0,1°)", x=0.02, ha="left", fontsize=11,
             fontweight="bold")
fg.salvar(fig, "07_mapas_indices_climaticos")

# 8. DEF diário por z vs normal mensal ------------------------------------------------------
bh_normal = pd.read_parquet(d / "balanco_hidrico_pontos.parquet")
zs = sorted(bh_normal.z_cm.unique())
fig, ax = plt.subplots(figsize=(6, 3.8))
med_d = [df[f"def_mm_z{z}"].median() for z in zs]
q_d = [df[f"def_mm_z{z}"].quantile([0.1, 0.9]).to_numpy() for z in zs]
med_n = bh_normal.groupby("z_cm")["def"].median().reindex(zs)
ax.fill_between(zs, [q[0] for q in q_d], [q[1] for q in q_d], color=fg.COR_1, alpha=0.15, lw=0)
ax.plot(zs, med_d, color=fg.COR_1, lw=2, marker="o", ms=5, label="balanço diário (mediana, faixa p10–p90)")
ax.plot(zs, med_n, color=fg.COR_2, lw=2, marker="s", ms=5, label="balanço com normais mensais (mediana)")
ax.set_xticks(zs)
ax.set_xlabel("Profundidade radicular z (cm)  —  CAD = DTA × z")
ax.set_ylabel("Deficiência hídrica anual (mm)")
ax.legend(fontsize=8)
ax.set_title("Deficiência hídrica: balanço diário × normal mensal")
fg.salvar(fig, "08_deficiencia_diario_vs_normal")
print("ok")
