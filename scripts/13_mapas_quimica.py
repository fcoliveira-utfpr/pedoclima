"""Etapa 2: mapas de pH, V%, CTC e Al³⁺ (0–20 cm) com incerteza, região Sul, ~1 km.

Treino: perfis do BDSolos + pontos do SoilData (só pH e CTC; os demais atributos não
existem no SoilData). Covariáveis do release `covariaveis-v1` (script 12).
Validação cruzada espacial em blocos de 1°. Mapas (quantis 5, 50 e 95 %) vão para o
release `mapas-v1`; as métricas para data/processed e as figuras para figuras/14–15.

Uso: uv run --extra ml --extra spatial python scripts/13_mapas_quimica.py
"""

import tempfile
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio

from pedoclima import figuras as fg
from pedoclima.analise.ml import blocos_espaciais
from pedoclima.config import caminho, carregar_config
from pedoclima.mapeamento import predicao as pr
from pedoclima.mapeamento.geologia import CLASSES
from pedoclima.releases import publicar

cfg = carregar_config()["mapeamento"]
Q = cfg["quantis"]
ROT = {"ph_h2o": ("pH em água", ""), "v_pct": ("V", "%"), "ctc": ("CTC", "cmolc/kg"),
       "al": ("Al³⁺", "cmolc/kg")}
LIMITES = {"ph_h2o": (3, 9), "v_pct": (0, 100), "ctc": (0, None), "al": (0, None)}

pontos = pd.read_parquet(caminho("interim") / "pontos_mapeamento.parquet")
pontos["bloco"] = blocos_espaciais(pontos["lon"], pontos["lat"], 1.0)

# Pilha de covariáveis (temporária)
tmp = Path(tempfile.mkdtemp(prefix="pedoclima_mapas_"))
tif_cov = tmp / "covariaveis.tif"
urllib.request.urlretrieve(cfg["release_mapas"].replace("mapas-v1", "covariaveis-v1")
                           + "/covariaveis_sul_1km.tif", tif_cov)
with rasterio.open(tif_cov) as src:
    pilha, perfil = src.read(), src.profile
    nomes = list(src.descriptions)
tif_cov.unlink()

grade = pd.DataFrame(pilha.reshape(len(nomes), -1).T, columns=nomes)
terra = grade["P_anual"].notna().to_numpy()
grade = grade[terra]
grade["geologia"] = grade["geologia"].map(CLASSES)
Xg = pr.matriz(grade)

metricas, oof, mapas, arquivos = [], {}, {}, []
for at in cfg["atributos"]:
    s = pontos.dropna(subset=[at]).reset_index(drop=True)
    X = pr.matriz(s)
    m, pred = pr.validar(X, s[at], s["bloco"], Q, at)
    metricas.append({"atributo": at, **m, "n_bdsolos": int((s.fonte == "bdsolos").sum()),
                     "n_soildata": int((s.fonte == "soildata").sum())})
    oof[at] = (s[at].to_numpy(), pred, s["fonte"].to_numpy())

    final = pr.modelo(Q).fit(X, pr.transformar(s[at], at))
    q = pr.destransformar(pr.prever(final, Xg), at)
    q = np.clip(q, *LIMITES[at])
    arr = np.full((len(Q), terra.size), np.nan, dtype="float32")
    arr[:, terra] = q.T
    arr = arr.reshape(len(Q), *pilha.shape[1:])
    mapas[at] = arr

    tif = tmp / f"{at}_0_20cm_1km.tif"
    with rasterio.open(tif, "w", **{**perfil, "count": len(Q)}) as dst:
        dst.write(arr)
        for i, qq in enumerate(Q, start=1):
            dst.set_band_description(i, f"q{int(qq * 100):02d}")
    arquivos.append(tif)
    print(f"{at}: R² = {m['r2']:.2f}, RMSE = {m['rmse']:.2f}, PICP90 = {m['picp']:.2f}, n = {m['n']}")

metricas = pd.DataFrame(metricas)
out = caminho("processed")
out.mkdir(parents=True, exist_ok=True)
metricas.to_csv(out / "mapas_metricas_cv.csv", index=False)

notas = ("Mapas de pH em água, V (%), CTC e Al³⁺ (cmolc/kg), camada 0–20 cm, grade 0,01° "
         "(~1 km, EPSG:4326), PR, SC e RS. Cada arquivo tem 3 bandas: quantis 5, 50 e 95 % "
         "(XGBoost quantílico). Uso e cobertura de referência: MapBiomas "
         f"{carregar_config()['mapeamento']['ano_uso']}.\n\nValidação cruzada espacial (blocos de 1°):\n\n"
         + "```\n" + metricas.round(3).to_string(index=False) + "\n```"
         + "\n\nGerado por scripts/13_mapas_quimica.py.")
publicar(arquivos, "mapas-v1", "Mapas da química do solo 0–20 cm (1 km)", notas)
for f in arquivos:
    f.unlink()
tmp.rmdir()

# 14. Mapas: mediana e largura do intervalo de 90 % -----------------------------------------
fg.estilo()
t = perfil["transform"]
ext = [t.c, t.c + t.a * pilha.shape[2], t.f + t.e * pilha.shape[1], t.f]
fig, axs = plt.subplots(2, 4, figsize=(15, 8.2), layout="constrained")
for j, at in enumerate(cfg["atributos"]):
    nome, un = ROT[at]
    for i, (arr, tit) in enumerate([(mapas[at][1], "mediana"),
                                    (mapas[at][2] - mapas[at][0], "largura do IP 90 %")]):
        ax = axs[i, j]
        vmin, vmax = np.nanpercentile(arr, [2, 98])
        im = ax.imshow(arr, extent=ext, cmap=fg.SEQ, vmin=vmin, vmax=vmax, interpolation="nearest")
        fg.base_mapa(ax)
        cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
        cb.outline.set_visible(False)
        if un:
            cb.set_label(un)
        ax.set_title(f"{nome} — {tit}", fontsize=9)
fig.suptitle("Química do solo 0–20 cm prevista (XGBoost quantílico, ~1 km) e incerteza",
             x=0.01, ha="left", fontsize=11, fontweight="bold")
fg.salvar(fig, "14_mapas_quimica_incerteza")

# 15. Observado x previsto na validação espacial ------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(14, 3.8), layout="constrained")
for ax, at in zip(axs, cfg["atributos"]):
    y, pred, fonte = oof[at]
    med = pred[:, 1]
    for f, cor, mk in [("soildata", fg.COR_2, "s"), ("bdsolos", fg.COR_1, "o")]:
        k = fonte == f
        if k.any():
            ax.scatter(y[k], med[k], s=7, c=cor, marker=mk, alpha=0.45, edgecolor="none",
                       label={"bdsolos": "BDSolos", "soildata": "SoilData"}[f])
    lim = [np.nanpercentile(np.r_[y, med], 0.5), np.nanpercentile(np.r_[y, med], 99.5)]
    ax.plot(lim, lim, color=fg.TEXTO_2, lw=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    m = metricas.set_index("atributo").loc[at]
    nome, un = ROT[at]
    ax.set_title(f"{nome}   R² = {m.r2:.2f} · cobertura IP90 = {m.picp:.0%}".replace(".", ",")
                 .replace("%", " %"), fontsize=9)
    ax.set_xlabel(f"Observado {f'({un})' if un else ''}")
    ax.set_ylabel("Previsto (mediana)")
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, markerscale=2.5)
fig.suptitle("Validação cruzada espacial (blocos de 1°)", x=0.01, ha="left", fontsize=11,
             fontweight="bold")
fg.salvar(fig, "15_validacao_espacial_mapas")
print(metricas.round(3).to_string(index=False))
