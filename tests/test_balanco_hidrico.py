import numpy as np
import pytest

from pedoclima.climate import awc_para_dta, bhc_por_profundidade, cad_de_dta, etp_mensal

# Normais aproximadas de um local do oeste do Paraná (~25° S), com estação seca acentuada
TEMP = [25.5, 25.3, 24.5, 21.8, 18.6, 16.8, 16.7, 18.5, 19.9, 22.5, 23.9, 25.0]
PREC = np.array([180, 160, 140, 60, 40, 30, 20, 25, 80, 200, 170, 180], dtype=float)


def test_conversoes_awc_dta_cad():
    dta = awc_para_dta(0.12)
    assert dta == pytest.approx(1.2)  # mm/cm
    assert cad_de_dta(dta, 50) == pytest.approx(60.0)  # mm
    assert np.allclose(cad_de_dta(1.0, np.array([10, 20, 40])), [10, 20, 40])


def test_etp_ordem_de_grandeza():
    assert 900 < etp_mensal(TEMP, -25.0).sum() < 1300


def test_bhc_por_profundidade_fecha_e_deficiencia_diminui_com_z():
    etp = etp_mensal(TEMP, -25.0)
    r = bhc_por_profundidade(PREC, etp, dta=1.2, z_cm=[20, 40, 100])
    assert list(r["cad_mm"]) == pytest.approx([24, 48, 120])
    assert np.allclose(r["etr"] + r["exc"], PREC.sum(), atol=0.5)
    assert np.allclose(r["etr"] + r["def"], etp.sum(), atol=0.5)
    assert r["def"].is_monotonic_decreasing


def test_bhc_varios_locais_e_dta_ausente():
    etp = etp_mensal(TEMP, -25.0)
    p = np.stack([PREC, PREC], axis=1)
    e = np.stack([etp, etp], axis=1)
    r = bhc_por_profundidade(p, e, dta=np.array([1.2, np.nan]), z_cm=[40])
    assert np.isfinite(r.loc[0, "def"])
    assert np.isnan(r.loc[1, "def"])
