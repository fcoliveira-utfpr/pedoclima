"""Geologia 1:250.000 do IBGE (BDIA, versão 2026) em classes de material de origem.

As classes são as mesmas da etapa 1 (pedoclima.soil.covariaveis), mas derivadas do mapa,
para existirem em todo pixel: tipo e subtipo de rocha, idade (sedimentos cenozoicos) e
nome da unidade (separa arenitos de pelitos na Bacia do Paraná).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES = {1: "basalto", 2: "vulcânica ácida", 3: "cristalino", 4: "arenito", 5: "pelito",
           6: "sedimentos recentes"}
CODIGO = {v: k for k, v in CLASSES.items()}

ARENITOS = {"Caiuá", "Vale do Rio do Peixe", "Rio Paraná", "Goio Erê", "Marília",
            "Santo Anastácio", "Botucatu", "Pirambóia", "Rosário do Sul", "Tupanciretã",
            "Furnas", "Guaritas", "Arenitos Interderrames", "Santa Bárbara", "Itaqueri",
            "Camarinha"}


def classificar(df: pd.DataFrame) -> pd.Series:
    """Classe de material de origem de cada polígono (NA para água e sem informação)."""
    tipo = df["nm_tp_roc"].fillna("")
    sub = df["nm_stp_roc"].fillna("")
    periodo = df["nm_tempo_g"].fillna("").str.split().str[2]
    out = pd.Series(pd.NA, index=df.index, dtype="string")
    regras = [
        (periodo.isin(["Quaternário", "Neógeno", "Paleógeno"]) & tipo.str.contains("Sediment"),
         "sedimentos recentes"),
        (sub.str.contains("Vulcânica básica|Plutônica básica|alcalina"), "basalto"),
        (sub.str.contains("Vulcânica ácida"), "vulcânica ácida"),
        (tipo.str.contains("Metamórfica") | sub.str.contains("Plutônica ácida|Vulcanossedimentar"),
         "cristalino"),
        (tipo.str.contains("Sediment") & df["nm_unidade"].isin(ARENITOS), "arenito"),
        (tipo.str.contains("Sediment"), "pelito"),
    ]
    for cond, classe in regras:
        out = out.mask(out.isna() & cond, classe)
    return out


def rasterizar(gdf, transform, largura: int, altura: int) -> np.ndarray:
    """Códigos (CLASSES) na grade; 0 onde não há classe. Valor do polígono no centro do pixel."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    g = gdf.assign(cod=classificar(gdf).map(CODIGO)).dropna(subset=["cod"])
    formas = ((geom, int(c)) for geom, c in zip(g.geometry, g["cod"]))
    return rasterize(formas, out_shape=(altura, largura), transform=Affine(*transform[:6]),
                     fill=0, dtype="uint8")
