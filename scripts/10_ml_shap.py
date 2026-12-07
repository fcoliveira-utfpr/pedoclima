"""Etapa 1 (não linear): XGBoost + SHAP para separar clima, textura, intemperismo,
material de origem e uso, com validação cruzada espacial em blocos de 1°.

Entrada: data/interim (scripts 02, 03, 06). Saída: data/processed/ml_*.csv e ml_shap_*.parquet
"""

import numpy as np
import pandas as pd

from pedoclima.analise import ml
from pedoclima.analise.base import CLIM, QUIM, carregar
from pedoclima.analise.efeito_parcial import log_se_assimetrica
from pedoclima.config import caminho

df = carregar()
TEXTURA = ["argila", "areia"]
INTEMP = ["fe2o3_0_100", "ki_0_100"]
CATEG = ["material_classe", "uso_classe"]
BLOCOS = {"Clima": CLIM, "Textura": TEXTURA, "Intemperismo (Fe₂O₃, Ki)": INTEMP,
          "Material de origem": ["material_classe"], "Uso do solo": ["uso_classe"]}

df["bloco_1g"] = ml.blocos_espaciais(df["lon"], df["lat"], 1.0)
out = caminho("processed")
out.mkdir(parents=True, exist_ok=True)

metricas, importancias = [], []
for y in QUIM:
    s = df.dropna(subset=[y, *CLIM, "argila"]).reset_index(drop=True)
    alvo = log_se_assimetrica(s[y])
    X = ml.matriz(s, CLIM + TEXTURA + INTEMP, CATEG)

    for nome, grupos in [("aleatória", None), ("espacial (blocos 1°)", s["bloco_1g"])]:
        metricas.append({"y": y, "validacao": nome, "n": len(s), **ml.validar(X, alvo, grupos)})
    # Só o clima, para medir quanto ele prevê sozinho fora da amostra
    metricas.append({"y": y, "validacao": "espacial, só clima", "n": len(s),
                     **ml.validar(s[CLIM], alvo, s["bloco_1g"])})

    sv = ml.shap(X, alvo)
    imp = ml.importancia_por_bloco(sv, BLOCOS)
    importancias.append(imp.rename(y))
    pd.concat([s[["id_ponto", "uso_classe", "material_classe"]],
               X.add_prefix("x__"), sv.add_prefix("shap__")], axis=1).assign(
        y_valor=alvo).to_parquet(out / f"ml_shap_{y}.parquet", index=False)

metricas = pd.DataFrame(metricas)
importancias = pd.DataFrame(importancias)
metricas.to_csv(out / "ml_metricas.csv", index=False)
importancias.to_csv(out / "ml_importancia_blocos.csv")

pd.set_option("display.width", 200)
print(metricas.pivot_table(index="y", columns="validacao",
                           values=["xgb_r2", "linear_r2"]).round(2).loc[QUIM].to_string())
print((importancias.loc[QUIM] * 100).round(0).to_string())
print("blocos espaciais:", df["bloco_1g"].nunique(), "| mediana de pontos por bloco:",
      int(np.median(df["bloco_1g"].value_counts())))
