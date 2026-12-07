"""Normais climáticas do BR-DWGD (Xavier) e AWC nos pontos; balanço hídrico por profundidade z.

Entrada: data/interim/bdsolos_sul_0_20cm.parquet (script 02).
Saída: data/interim/clima_awc_pontos.parquet e data/interim/balanco_hidrico_pontos.parquet.
"""

import numpy as np
import pandas as pd

from pedoclima.climate import awc_para_dta, bhc_por_profundidade, etp_mensal
from pedoclima.config import caminho, carregar_config
from pedoclima.gee import inicializar
from pedoclima.gee.amostragem import amostrar
from pedoclima.gee.awc import imagem_awc
from pedoclima.gee.xavier import normais_mensais

cfg = carregar_config()
inicializar()

pontos = pd.read_parquet(caminho("interim") / "bdsolos_sul_0_20cm.parquet")[["id_ponto", "lon", "lat"]]

clima = amostrar(normais_mensais(), pontos, escala_m=11132)
awc = amostrar(imagem_awc(), pontos, escala_m=250)
tab = pontos.merge(clima, on="id_ponto").merge(awc, on="id_ponto")
tab["dta_mm_cm"] = awc_para_dta(tab["awc"])
tab.to_parquet(caminho("interim") / "clima_awc_pontos.parquet", index=False)

meses = [f"{m:02d}" for m in range(1, 13)]
P = tab[[f"P_{m}" for m in meses]].to_numpy().T
if cfg["clima"]["etp"] == "eto":
    ETP = tab[[f"ETo_{m}" for m in meses]].to_numpy().T
else:
    ETP = np.column_stack([
        etp_mensal(r, lat) for r, lat in zip(tab[[f"Tmed_{m}" for m in meses]].to_numpy(), tab["lat"])
    ])

bh = bhc_por_profundidade(P, ETP, tab["dta_mm_cm"].to_numpy(), cfg["balanco_hidrico"]["z_raiz_cm"])
bh["id_ponto"] = tab["id_ponto"].to_numpy()[bh["local"]]
bh = bh.drop(columns="local")
bh.to_parquet(caminho("interim") / "balanco_hidrico_pontos.parquet", index=False)

print(f"Pontos: {len(tab)} | sem clima: {tab['P_01'].isna().sum()} | sem AWC: {tab['awc'].isna().sum()}"
      f" | AWC preenchido por vizinhos: {int(tab['awc_preenchido'].sum())}")
print("P anual (mm):", tab[[f"P_{m}" for m in meses]].sum(axis=1).describe().round(0).to_dict())
print("ETo anual (mm):", tab[[f"ETo_{m}" for m in meses]].sum(axis=1).describe().round(0).to_dict())
print("DTA (mm/cm):", tab["dta_mm_cm"].describe().round(2).to_dict())
print(bh.groupby("z_cm")[["cad_mm", "def", "exc"]].median().round(0))
