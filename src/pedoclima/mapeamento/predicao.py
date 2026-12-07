"""Predição espacial com XGBoost quantílico e validação cruzada espacial.

Um único modelo estima os quantis 5, 50 e 95 % (perda pinball). A mediana é o mapa; o
intervalo 5–95 % é a incerteza (intervalo de predição de 90 %). Quantis são invariantes a
transformações monotônicas, então o ajuste em log1p (Al³⁺, CTC) volta exato com expm1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from pedoclima.mapeamento.geologia import CLASSES

NUMERICAS = ["P_anual", "ETo_anual", "Tmed_anual", "Tmin_jul", "P_cv_mensal", "P_menos_ETo",
             "awc", "altitude", "declividade", "tpi_5km", "argila_mb", "areia_mb",
             "uso_floresta", "uso_campo", "uso_silvicultura", "uso_pastagem", "uso_agricultura",
             "uso_mosaico"]
LOG = {"al", "ctc"}
PARAMS = {"n_estimators": 500, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.8,
          "colsample_bytree": 0.8, "min_child_weight": 5, "reg_lambda": 1.0}


def matriz(df: pd.DataFrame) -> pd.DataFrame:
    """Covariáveis numéricas + geologia em one-hot com todas as classes (mesma ordem sempre)."""
    geo = pd.Categorical(df["geologia"], categories=list(CLASSES.values()))
    dummies = pd.get_dummies(geo, prefix="geo", prefix_sep="=", dtype=float)
    dummies.index = df.index
    return pd.concat([df[NUMERICAS].astype(float), dummies], axis=1)


def transformar(y: pd.Series, atributo: str) -> pd.Series:
    return np.log1p(y.clip(lower=0)) if atributo in LOG else y


def destransformar(q: np.ndarray, atributo: str) -> np.ndarray:
    return np.expm1(q) if atributo in LOG else q


def modelo(quantis) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(quantis),
                            random_state=0, n_jobs=4, **PARAMS)


def prever(m: xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """(n, quantis), ordenado em cada linha para evitar cruzamento de quantis."""
    return np.sort(m.predict(X), axis=1)


def validar(X: pd.DataFrame, y: pd.Series, grupos: pd.Series, quantis, atributo: str,
            k: int = 5) -> tuple[dict, np.ndarray]:
    """Validação cruzada espacial (GroupKFold) com y na escala original.

    Ajusta na escala transformada e devolve métricas e predições fora da amostra na
    escala original.
    """
    yt = transformar(y, atributo)
    pred = np.full((len(y), len(quantis)), np.nan)
    for tr, te in GroupKFold(k).split(X, yt, grupos):
        pred[te] = prever(modelo(quantis).fit(X.iloc[tr], yt.iloc[tr]), X.iloc[te])
    pred = destransformar(pred, atributo)
    med = pred[:, len(quantis) // 2]
    dentro = (y.to_numpy() >= pred[:, 0]) & (y.to_numpy() <= pred[:, -1])
    return {
        "r2": r2_score(y, med),
        "rmse": mean_squared_error(y, med) ** 0.5,
        "vies": float(np.mean(med - y)),
        "picp": float(dentro.mean()),
        "largura_media": float(np.mean(pred[:, -1] - pred[:, 0])),
        "n": len(y),
    }, pred
