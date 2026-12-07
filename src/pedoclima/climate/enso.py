"""Índices ENSO mensais lidos direto da NOAA: ONI (CPC) e MEI.v2 (PSL)."""

from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd

from pedoclima.fontes import url

# Trimestre do ONI -> mês central
_ONI_MES = {s: i + 1 for i, s in enumerate(
    ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"])}


def _texto(nome: str) -> str:
    with urllib.request.urlopen(url(nome), timeout=60) as r:
        return r.read().decode("utf-8", "replace")


def oni() -> pd.Series:
    """ONI (anomalia de TSM no Niño 3.4, °C), indexado pelo mês central do trimestre."""
    df = pd.read_csv(io.StringIO(_texto("oni")), sep=r"\s+")
    datas = pd.to_datetime({"year": df["YR"], "month": df["SEAS"].map(_ONI_MES), "day": 1})
    return pd.Series(df["ANOM"].to_numpy(float), index=datas, name="oni").sort_index()


def mei() -> pd.Series:
    """MEI.v2 bimestral (DJ, JF, ..., ND), indexado pelo segundo mês do bimestre."""
    linhas = _texto("mei").splitlines()
    ano_ini, ano_fim = map(int, linhas[0].split()[:2])
    valores = {}
    for ln in linhas[1:]:
        partes = ln.split()
        if len(partes) == 13 and partes[0].isdigit() and ano_ini <= int(partes[0]) <= ano_fim:
            for m, v in enumerate(partes[1:], start=1):
                valores[pd.Timestamp(int(partes[0]), m, 1)] = float(v)
    s = pd.Series(valores, name="mei").sort_index()
    return s.where(s > -999, np.nan).dropna()
