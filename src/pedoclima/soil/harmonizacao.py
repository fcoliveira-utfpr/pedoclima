"""Harmonização de profundidade: horizontes/camadas -> camada fixa (ex.: 0–20 cm).

A média é ponderada pela espessura de sobreposição de cada horizonte com a camada alvo.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def media_ponderada_camada(
    df: pd.DataFrame,
    variaveis: Sequence[str],
    topo_alvo: float = 0,
    base_alvo: float = 20,
    id_col: str = "id_ponto",
    topo_col: str = "topo_cm",
    base_col: str = "base_cm",
    cobertura_minima: float = 0.5,
) -> pd.DataFrame:
    """Agrega horizontes de cada perfil para a camada [topo_alvo, base_alvo].

    Parâmetros
    ----------
    df : tabela em formato longo, uma linha por horizonte.
    variaveis : colunas a agregar.
    cobertura_minima : fração mínima da camada alvo que precisa estar coberta por
        horizontes com valor; abaixo disso o resultado é NaN.

    Retorna
    -------
    DataFrame com uma linha por `id_col`, as variáveis agregadas e, para cada variável,
    a coluna `<var>_cobertura` (fração da camada coberta por dados).
    """
    if base_alvo <= topo_alvo:
        raise ValueError("base_alvo deve ser maior que topo_alvo")

    espessura_alvo = base_alvo - topo_alvo
    d = df.copy()
    d["_sobrep"] = (
        np.minimum(d[base_col], base_alvo) - np.maximum(d[topo_col], topo_alvo)
    ).clip(lower=0)
    d = d[d["_sobrep"] > 0]

    linhas = []
    for pid, g in d.groupby(id_col, sort=False):
        linha: dict[str, float] = {id_col: pid}
        for v in variaveis:
            valido = g[v].notna()
            peso = g.loc[valido, "_sobrep"]
            cobertura = peso.sum() / espessura_alvo
            linha[f"{v}_cobertura"] = cobertura
            if cobertura >= cobertura_minima and peso.sum() > 0:
                linha[v] = float(np.average(g.loc[valido, v], weights=peso))
            else:
                linha[v] = np.nan
        linhas.append(linha)

    colunas = [id_col, *variaveis, *(f"{v}_cobertura" for v in variaveis)]
    return pd.DataFrame(linhas, columns=colunas)
