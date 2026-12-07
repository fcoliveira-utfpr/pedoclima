import numpy as np
import pandas as pd
import pytest

from pedoclima.climate.indices import balanco_diario, indices_chuva

DIAS = pd.date_range("1960-01-01", "2020-12-31", freq="D")
RNG = np.random.default_rng(0)
P = pd.Series(RNG.gamma(0.35, 13.0, len(DIAS)) * (RNG.random(len(DIAS)) < 0.4), DIAS)
ETO = pd.Series(3.5 + 1.5 * np.sin(2 * np.pi * DIAS.dayofyear / 365), DIAS)
ONI = pd.Series(RNG.normal(0, 1, 61 * 12), pd.date_range("1960-01-01", periods=61 * 12, freq="MS"))


def test_balanco_diario_deficiencia_diminui_com_cad():
    r20 = balanco_diario(P, ETO, 20.0, (1991, 2019))
    r100 = balanco_diario(P, ETO, 100.0, (1991, 2019))
    assert r100["def_mm"] < r20["def_mm"]
    assert r100["exc_mm"] < r20["exc_mm"]
    assert 0 <= r20["isna_medio"] <= 1


def test_indices_chuva_valores_plausiveis():
    r = indices_chuva(P, ETO, (1991, 2019), ONI, ONI)
    assert 0 <= r["freq_seca_spi12"] <= 1
    assert abs(r["r_spi3_oni"]) < 0.2  # ruído sem relação
    assert r["dias_chuva_ano"] == pytest.approx(365 * 0.4 * (P[P > 0] >= 1).mean(), rel=0.1)
    assert r["veranico_max_medio_d"] >= 5
