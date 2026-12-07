import numpy as np
import pandas as pd
import pytest

from pedoclima.soil.bdsolos import _dist_km, _dms, _numero, _utm_para_lonlat


def test_numero_virgula_e_limite_deteccao():
    v, ld = _numero(pd.Series(["4,5", "<1", "", None, "12"]))
    assert v.tolist()[:2] == [4.5, 0.5]
    assert np.isnan(v[2]) and np.isnan(v[3])
    assert ld.tolist() == [False, True, False, False, False]


def test_dms():
    r = _dms(pd.Series(["26"]), pd.Series(["30"]), pd.Series(["36"]))
    assert r[0] == pytest.approx(26.51)


def test_utm_troca_ne_e_escolhe_fuso():
    # Águas Frias (SC), fuso 22S; a segunda linha tem N e E trocados
    n = pd.Series([7032383, 312589])
    e = pd.Series([312589, 7032383])
    ref_lat = pd.Series([-26.88, -26.88])
    ref_lon = pd.Series([-52.86, -52.86])
    lon, lat = _utm_para_lonlat(n, e, ref_lat, ref_lon)
    assert np.allclose(lon, -52.886, atol=0.01)
    assert np.allclose(lat, -26.818, atol=0.01)


def test_distancia():
    assert _dist_km(0, 0, 0, 1) == pytest.approx(111.2, abs=0.2)
