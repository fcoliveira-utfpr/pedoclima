import numpy as np
import pandas as pd
import pytest

from pedoclima.soil import media_ponderada_camada


def test_media_ponderada_dois_horizontes():
    df = pd.DataFrame(
        {
            "id_ponto": ["a", "a", "a"],
            "topo_cm": [0, 10, 30],
            "base_cm": [10, 30, 60],
            "ph": [5.0, 6.0, 7.0],
        }
    )
    r = media_ponderada_camada(df, ["ph"])
    # 10 cm de 5,0 + 10 cm de 6,0 -> 5,5; o horizonte 30–60 não entra
    assert r.loc[0, "ph"] == pytest.approx(5.5)
    assert r.loc[0, "ph_cobertura"] == pytest.approx(1.0)


def test_cobertura_insuficiente_gera_nan():
    df = pd.DataFrame(
        {"id_ponto": ["b"], "topo_cm": [0], "base_cm": [5], "ph": [5.0]}
    )
    r = media_ponderada_camada(df, ["ph"], cobertura_minima=0.5)
    assert np.isnan(r.loc[0, "ph"])
    assert r.loc[0, "ph_cobertura"] == pytest.approx(0.25)


def test_valores_ausentes_ignorados():
    df = pd.DataFrame(
        {
            "id_ponto": ["c", "c"],
            "topo_cm": [0, 10],
            "base_cm": [10, 20],
            "ph": [5.0, np.nan],
            "al": [1.0, 2.0],
        }
    )
    r = media_ponderada_camada(df, ["ph", "al"])
    assert r.loc[0, "ph"] == pytest.approx(5.0)
    assert r.loc[0, "ph_cobertura"] == pytest.approx(0.5)
    assert r.loc[0, "al"] == pytest.approx(1.5)
