"""Leitura do Brazilian Soil Dataset 2024 (SoilData/MapBiomas, doi:10.60502/SoilData/BCAV2B).

O arquivo é lido direto do release do GitHub (ver `fontes` no config).
"""

from __future__ import annotations

import pandas as pd

from pedoclima.fontes import url


def ler(ufs: list[str] | None = None, apenas_georreferenciados: bool = True,
        **kwargs) -> pd.DataFrame:
    """Lê o dataset em formato longo (uma linha por camada), com `id_ponto` único."""
    df = pd.read_csv(url("soildata"), sep="\t", low_memory=False, **kwargs)
    if ufs:
        df = df[df["estado_id"].isin(ufs)]
    if apenas_georreferenciados:
        df = df[df["coord_x"].notna() & df["coord_y"].notna()]
    df = df.copy()
    if {"dataset_id", "observacao_id"} <= set(df.columns):
        df["id_ponto"] = df["dataset_id"] + "|" + df["observacao_id"]
    return df
