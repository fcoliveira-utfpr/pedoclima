"""Etapa 1 (não linear): XGBoost com validação cruzada espacial e SHAP.

Os valores SHAP vêm do TreeSHAP exato do próprio XGBoost (`pred_contribs=True`;
Lundberg et al., 2020). A validação cruzada usa blocos espaciais (GroupKFold), para que
pontos vizinhos não fiquem em treino e teste ao mesmo tempo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

PARAMS = {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 1.0}


def blocos_espaciais(lon: pd.Series, lat: pd.Series, tamanho_graus: float = 1.0) -> pd.Series:
    """Identificador do bloco quadrado de `tamanho_graus` que contém cada ponto."""
    return (np.floor(lon / tamanho_graus).astype(int).astype(str) + "_"
            + np.floor(lat / tamanho_graus).astype(int).astype(str))


def matriz(df: pd.DataFrame, numericas: list[str], categoricas: list[str]) -> pd.DataFrame:
    """Numéricas como estão (NaN permitido) + categóricas em one-hot (`classe=valor`)."""
    dummies = [pd.get_dummies(df[c], prefix=c, prefix_sep="=", dtype=float) for c in categoricas]
    return pd.concat([df[numericas].astype(float), *dummies], axis=1)


def modelo(**kw) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(**{**PARAMS, "random_state": 0, "n_jobs": 4, **kw})


def validar(X: pd.DataFrame, y: pd.Series, grupos: pd.Series | None, k: int = 5) -> dict:
    """R² e RMSE fora da amostra (XGBoost e regressão linear de referência).

    grupos=None -> KFold aleatório (otimista); com grupos -> GroupKFold espacial.
    """
    cv = GroupKFold(k) if grupos is not None else KFold(k, shuffle=True, random_state=0)
    pred = {"xgb": np.full(len(y), np.nan), "linear": np.full(len(y), np.nan)}
    Xl = X.fillna(X.median())  # a regressão linear não aceita NaN
    for tr, te in cv.split(X, y, grupos):
        pred["xgb"][te] = modelo().fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        pred["linear"][te] = LinearRegression().fit(Xl.iloc[tr], y.iloc[tr]).predict(Xl.iloc[te])
    return {f"{m}_{f}": fn(y, p) for m, p in pred.items()
            for f, fn in [("r2", r2_score),
                          ("rmse", lambda a, b: mean_squared_error(a, b) ** 0.5)]}


def shap(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Valores SHAP (mesmas unidades de y) do modelo ajustado com todos os dados."""
    m = modelo().fit(X, y)
    contrib = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], index=X.index, columns=X.columns)


def importancia_por_bloco(sv: pd.DataFrame, blocos: dict[str, list[str]]) -> pd.Series:
    """Média de |SHAP| somada dentro de cada bloco, normalizada para somar 1.

    Para one-hot, soma o SHAP das colunas da mesma variável antes do valor absoluto.
    """
    out = {}
    for nome, prefixos in blocos.items():
        cols = [c for c in sv.columns if any(c == p or c.startswith(f"{p}=") for p in prefixos)]
        out[nome] = sv[cols].sum(axis=1).abs().mean() if cols else 0.0
    s = pd.Series(out)
    return s / s.sum()
