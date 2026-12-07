"""Amostragem de imagens do GEE em pontos (DataFrame com lon/lat)."""

from __future__ import annotations

import ee
import pandas as pd


def amostrar(img: ee.Image, pontos: pd.DataFrame, escala_m: float, id_col: str = "id_ponto",
             lote: int = 500) -> pd.DataFrame:
    """Valor do pixel de `img` em cada ponto; retorna DataFrame com `id_col` + bandas."""
    linhas = []
    for i in range(0, len(pontos), lote):
        parte = pontos.iloc[i:i + lote]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([r.lon, r.lat]), {id_col: getattr(r, id_col)})
            for r in parte.itertuples()
        ])
        res = img.reduceRegions(fc, ee.Reducer.first(), scale=escala_m).getInfo()
        linhas += [f["properties"] for f in res["features"]]
    return pd.DataFrame(linhas)
