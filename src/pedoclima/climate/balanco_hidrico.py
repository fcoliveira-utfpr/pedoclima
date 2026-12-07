"""Balanço hídrico climatológico com CAD derivada da DTA do solo e da profundidade radicular.

Os cálculos de ETP (Thornthwaite, 1948) e do balanço de Thornthwaite & Mather (1955) vêm
da biblioteca `agrometeorologiapy`. Aqui ficam apenas a conversão AWC -> DTA -> CAD e a
aplicação para várias profundidades radiculares (z).

    DTA (mm/cm) = AWC (cm³/cm³) × 10
    CAD (mm)    = DTA (mm/cm) × z (cm)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from agrometeorologiapy import balanco_hidrico_climatologico_grade, thornthwaite_mensal


def awc_para_dta(awc: float | np.ndarray) -> np.ndarray:
    """Converte AWC (fração volumétrica, cm³/cm³) em DTA (mm de água por cm de solo)."""
    return np.asarray(awc, dtype=float) * 10.0


def cad_de_dta(dta: float | np.ndarray, z_cm: float | np.ndarray) -> np.ndarray:
    """CAD (mm) = DTA (mm/cm) × z (cm). Aceita escalares ou arrays (com broadcast).

    Para um balanço de cultura com aprofundamento radicular, passe `z_cm` como a série
    de profundidades por período; o resultado alimenta `balanco_hidrico_cultura`.
    """
    return np.asarray(dta, dtype=float) * np.asarray(z_cm, dtype=float)


def etp_mensal(temp: Sequence[float], latitude: float) -> np.ndarray:
    """ETP mensal (mm/mês) por Thornthwaite, via agrometeorologiapy."""
    df = thornthwaite_mensal(pd.DataFrame({"T_media_C": list(temp)}), lat=latitude)
    return df["ETP_mm_mes"].to_numpy()


def bhc_por_profundidade(
    precip: np.ndarray,
    etp: np.ndarray,
    dta: float | np.ndarray,
    z_cm: Sequence[float],
) -> pd.DataFrame:
    """Balanço hídrico climatológico (cíclico) para várias profundidades radiculares.

    Parâmetros
    ----------
    precip, etp : formato (12,) para um local ou (12, n) para n locais (mm/mês).
    dta : DTA (mm/cm), escalar ou (n,).
    z_cm : profundidades radiculares a avaliar (cm), p. ex. [20, 40, 60, 100].

    Retorna
    -------
    DataFrame longo com uma linha por local e profundidade: `local`, `z_cm`, `cad_mm`
    e os totais anuais `etr`, `def`, `exc` (mm), além de `arm_min` (mm).
    """
    p = np.asarray(precip, dtype=float)
    e = np.asarray(etp, dtype=float)
    if p.ndim == 1:
        p, e = p[:, None], e[:, None]
    n = p.shape[1]
    dta_arr = np.broadcast_to(np.asarray(dta, dtype=float), (n,))

    partes = []
    for z in z_cm:
        cad = cad_de_dta(dta_arr, z)
        valido = np.isfinite(cad) & (cad > 0)
        etr = np.full(n, np.nan)
        dfc = np.full(n, np.nan)
        exc = np.full(n, np.nan)
        arm_min = np.full(n, np.nan)
        if valido.any():
            bh = balanco_hidrico_climatologico_grade(
                p[:, valido], e[:, valido], CAD=cad[valido]
            )
            etr[valido] = bh["ETR"].sum(axis=0)
            dfc[valido] = bh["DEF"].sum(axis=0)
            exc[valido] = bh["EXC"].sum(axis=0)
            arm_min[valido] = bh["ARM"].min(axis=0)
        partes.append(
            pd.DataFrame(
                {
                    "local": np.arange(n),
                    "z_cm": z,
                    "cad_mm": cad,
                    "etr": etr,
                    "def": dfc,
                    "exc": exc,
                    "arm_min": arm_min,
                }
            )
        )
    return pd.concat(partes, ignore_index=True)
