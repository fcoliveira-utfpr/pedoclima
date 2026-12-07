"""Extração de séries diárias do BR-DWGD por célula da grade (0,1°).

Pontos na mesma célula compartilham a série; a extração é feita por célula única. Os valores
são baixados como inteiros brutos e convertidos localmente (bruto × escala + deslocamento).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import ee
import numpy as np
import pandas as pd

from pedoclima.config import carregar_config
from pedoclima.gee.xavier import VARIAVEIS

# Grade do BR-DWGD: transform [0.1, 0, -73.9, 0, -0.1, 5.4] (EPSG:4326)
X0, Y0, DX = -73.9, 5.4, 0.1


def celulas(pontos: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Células únicas (id_celula, lon, lat do centro) e o id_celula de cada ponto."""
    col = np.floor((pontos["lon"].to_numpy() - X0) / DX).astype(int)
    lin = np.floor((Y0 - pontos["lat"].to_numpy()) / DX).astype(int)
    ids = pd.Series([f"{l}_{c}" for l, c in zip(lin, col)], index=pontos.index, name="id_celula")
    cel = pd.DataFrame({"id_celula": ids, "lin": lin, "col": col}).drop_duplicates("id_celula")
    cel["lon"] = X0 + (cel["col"] + 0.5) * DX
    cel["lat"] = Y0 - (cel["lin"] + 0.5) * DX
    return cel.reset_index(drop=True)[["id_celula", "lon", "lat"]], ids


def _ano(var: str, ano: int, fim: str, cel: pd.DataFrame) -> pd.DataFrame:
    nome = VARIAVEIS[var][0]
    base = carregar_config()["clima"]["colecao"]
    inicio = f"{ano}-01-01"
    fim_ano = min(f"{ano + 1}-01-01", fim)
    col = ee.ImageCollection(f"{base}/{nome}").filterDate(inicio, fim_ano)
    datas = col.aggregate_array("system:time_start")
    img = col.toBands()
    img = img.unmask(img.focalMean(radius=2, kernelType="square", units="pixels"))  # litoral
    fc = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {"id_celula": r.id_celula})
        for r in cel.itertuples()
    ])
    res = img.reduceRegions(fc, ee.Reducer.first(), scale=11132).getInfo()
    datas = datas.getInfo()
    props = [f["properties"] for f in res["features"]]
    tab = pd.DataFrame(props).set_index("id_celula").sort_index(axis=1)
    # colunas "<system:index>_b1"; dentro de um ano o índice termina em AAAAMMDD
    tab = tab[sorted(tab.columns)].T
    if len(tab) != len(datas):
        raise RuntimeError(f"{var} {ano}: {len(tab)} bandas para {len(datas)} datas")
    tab.index = pd.to_datetime(sorted(datas), unit="ms").normalize()
    return tab


def extrair_diario(var: str, inicio: str, fim: str, cel: pd.DataFrame,
                   max_workers: int = 8) -> pd.DataFrame:
    """Série diária (linhas = datas, colunas = id_celula) em unidades físicas (float32)."""
    _, escala, desloc, _ = VARIAVEIS[var]
    anos = range(int(inicio[:4]), int(fim[:4]) + (0 if fim.endswith("01-01") else 1))
    with ThreadPoolExecutor(max_workers) as ex:
        partes = list(ex.map(lambda a: _ano(var, a, fim, cel), anos))
    df = pd.concat(partes).sort_index()
    return (df.astype("float64") * escala + desloc).astype("float32")
