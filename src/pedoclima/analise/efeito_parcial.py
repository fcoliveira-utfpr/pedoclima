"""Etapa 1: efeito parcial do clima sobre a química do solo, controlando textura,
material de origem e uso.

Os efeitos são padronizados (y e x em desvios-padrão), de modo que o coeficiente bruto
equivale aproximadamente a uma correlação de Pearson e os modelos são comparáveis entre si.
Erros-padrão agrupados por levantamento (`trabalho`): perfis de um mesmo levantamento
compartilham laboratório, método e época de coleta.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf


def padronizar(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def ajustar(df: pd.DataFrame, formula: str, grupo: str = "trabalho"):
    """OLS com erros-padrão agrupados por `grupo`."""
    return smf.ols(formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df[grupo])[0]}
    )


def efeitos(df: pd.DataFrame, y: str, xs: list[str], modelos: dict[str, str],
            grupo: str = "trabalho") -> pd.DataFrame:
    """Coeficiente padronizado de cada x em cada modelo de controle.

    df: já com y e xs padronizados e sem faltantes nas colunas usadas.
    modelos: nome -> termos de controle (fórmula patsy; "" = sem controle).
    """
    linhas = []
    for x in xs:
        for nome, controles in modelos.items():
            f = f"{y} ~ {x}" + (f" + {controles}" if controles else "")
            m = ajustar(df, f, grupo)
            ic = m.conf_int().loc[x]
            linhas.append({"y": y, "x": x, "modelo": nome, "beta": m.params[x],
                           "ic_inf": ic[0], "ic_sup": ic[1], "p": m.pvalues[x], "n": int(m.nobs),
                           "r2_aj": m.rsquared_adj})
    return pd.DataFrame(linhas)


def particao_r2(df: pd.DataFrame, y: str, bloco_clima: str, bloco_controle: str) -> dict[str, float]:
    """Partição da variância (R² ajustado) entre clima e controles: fração exclusiva de cada
    bloco e fração compartilhada (Borcard et al., 1992)."""
    r2 = {k: smf.ols(f"{y} ~ {t}", data=df).fit().rsquared_adj for k, t in [
        ("clima", bloco_clima), ("controle", bloco_controle),
        ("ambos", f"{bloco_clima} + {bloco_controle}")]}
    return {
        "y": y,
        "so_clima": r2["ambos"] - r2["controle"],
        "so_controle": r2["ambos"] - r2["clima"],
        "compartilhada": r2["clima"] + r2["controle"] - r2["ambos"],
        "residuo": 1 - r2["ambos"],
        "r2_clima": r2["clima"], "r2_controle": r2["controle"], "r2_ambos": r2["ambos"],
        "n": len(df),
    }


def log_se_assimetrica(s: pd.Series, limiar: float = 1.0) -> pd.Series:
    """log1p quando a assimetria passa de `limiar` (Al³⁺, P, C, CTC)."""
    return np.log1p(s.clip(lower=0)) if s.skew() > limiar else s


def efeito_misto(df: pd.DataFrame, y: str, x: str, controles: str,
                 grupo: str = "trabalho") -> dict[str, float]:
    """Mesmo modelo com intercepto aleatório por levantamento (REML)."""
    m = smf.mixedlm(f"{y} ~ {x} + {controles}", data=df, groups=df[grupo]).fit(reml=True)
    ic = m.conf_int().loc[x]
    return {"y": y, "x": x, "beta": m.params[x], "ic_inf": ic[0], "ic_sup": ic[1],
            "p": m.pvalues[x], "var_levantamento": float(m.cov_re.iloc[0, 0]),
            "var_residual": float(m.scale), "n": int(m.nobs)}
