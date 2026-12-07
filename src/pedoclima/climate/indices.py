"""Índices climáticos por célula/ponto a partir das séries diárias do BR-DWGD.

Usa a agrometeorologiapy para SPI, SPEI, veranicos, chuva provável e o balanço hídrico
sequencial diário (balanco_hidrico_cultura com ETc = ETo e CAD = DTA × z).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from agrometeorologiapy import (
    balanco_hidrico_cultura,
    chuva_provavel,
    parametros_gama,
    spei,
    spi,
    veranicos,
)


def _anos(s: pd.Series | pd.DataFrame, anos: tuple[int, int]):
    return s[(s.index.year >= anos[0]) & (s.index.year <= anos[1])]


def indices_chuva(p_dia: pd.Series, eto_dia: pd.Series, anos: tuple[int, int],
                  oni: pd.Series, mei: pd.Series) -> dict[str, float]:
    """Índices de uma célula (independentes do solo).

    p_dia, eto_dia: séries diárias com DatetimeIndex (P pode ir além de ETo).
    anos: anos completos usados nas médias (ex.: (1991, 2019)).
    """
    r: dict[str, float] = {}
    p_mes = p_dia.resample("MS").sum(min_count=28)
    eto_mes = eto_dia.resample("MS").sum(min_count=28)
    comum = p_mes.index.intersection(eto_mes.dropna().index)

    spi3, spi12 = spi(p_mes, escala=3), spi(p_mes, escala=12)
    spei3 = spei(p_mes[comum], eto_mes[comum], escala=3)
    spei12 = spei(p_mes[comum], eto_mes[comum], escala=12)
    for nome, s in [("spi12", spi12), ("spei12", spei12), ("spi3", spi3), ("spei3", spei3)]:
        s_per = _anos(s, anos).dropna()
        r[f"freq_seca_{nome}"] = float((s_per <= -1).mean())

    # Teleconexão ENSO: correlação de Spearman (meses concorrentes, série completa)
    for nome_i, ind in [("oni", oni), ("mei", mei)]:
        for nome_s, s in [("spi3", spi3), ("spei3", spei3)]:
            par = pd.concat([s, ind], axis=1, join="inner").dropna()
            r[f"r_{nome_s}_{nome_i}"] = float(par.corr(method="spearman").iat[0, 1])

    # Chuva diária no período
    pd_per = _anos(p_dia, anos)
    por_ano = pd_per.groupby(pd_per.index.year)
    r["dias_chuva_ano"] = float(por_ano.apply(lambda x: (x >= 1).sum()).mean())
    r["sdii_mm"] = float(pd_per[pd_per >= 1].mean())  # intensidade média nos dias de chuva
    r["p95_dia_mm"] = float(pd_per[pd_per >= 1].quantile(0.95))

    ver = veranicos(pd_per.reset_index(drop=True), limiar=1.0, duracao_minima=5)
    anos_v = pd_per.index.year.to_numpy()[ver["inicio"].to_numpy()] if len(ver) else np.array([])
    ver = ver.assign(ano=anos_v)
    n_anos = anos[1] - anos[0] + 1
    r["veranicos_10d_ano"] = float((ver["duracao"] >= 10).sum() / n_anos)
    r["veranicos_15d_ano"] = float((ver["duracao"] >= 15).sum() / n_anos)
    maximos = ver.groupby("ano")["duracao"].max().reindex(range(anos[0], anos[1] + 1), fill_value=0)
    r["veranico_max_medio_d"] = float(maximos.mean())

    # Chuva anual provável (75 %) pela gama mista dos totais anuais
    tot = por_ano.sum()
    g = parametros_gama(tot.to_numpy())
    r["p_anual_provavel75_mm"] = float(chuva_provavel(g["alfa"], g["beta"], g["q"], 0.75))
    r["cv_p_anual"] = float(tot.std() / tot.mean())
    return r


def balanco_diario(p_dia: pd.Series, eto_dia: pd.Series, cad: float, anos: tuple[int, int],
                   anos_aquecimento: int = 1) -> dict[str, float]:
    """Balanço hídrico sequencial diário (Thornthwaite & Mather) para uma CAD.

    Começa `anos_aquecimento` antes do período para estabilizar o armazenamento.
    """
    ini = pd.Timestamp(anos[0] - anos_aquecimento, 1, 1)
    fim = pd.Timestamp(anos[1], 12, 31)
    d = pd.DataFrame({"Chuva": p_dia[ini:fim], "ETc": eto_dia[ini:fim]}).dropna()
    d["CAD"] = cad
    bh = balanco_hidrico_cultura(d.reset_index(drop=True))
    bh.index = d.index
    bh = _anos(bh, anos)
    ano = bh.groupby(bh.index.year)
    deficit = ano["DEF"].sum()
    return {
        "def_mm": float(deficit.mean()),
        "exc_mm": float(ano["EXC"].sum().mean()),
        "def_p90_mm": float(deficit.quantile(0.9)),
        "freq_anos_def100": float((deficit > 100).mean()),
        "dias_isna_lt05": float(ano["ISNA"].apply(lambda x: (x < 0.5).sum()).mean()),
        "isna_medio": float(bh["ISNA"].mean()),
    }
