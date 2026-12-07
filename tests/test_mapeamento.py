import numpy as np
import pandas as pd

from pedoclima.mapeamento import geologia
from pedoclima.mapeamento import predicao as pr


def test_classes_geologia():
    df = pd.DataFrame({
        "nm_tp_roc": ["Ígnea", "Ígnea", "Sedimentar", "Sedimentar", "Sedimentar", "Metamórfica", None],
        "nm_stp_roc": ["Vulcânica básica", "Vulcânica ácida-intermediária", "Sedimentar clástica",
                       "Sedimentar clástica", "Sedimentar clástica",
                       "Metamórfica regional de grau alto", None],
        "nm_unidade": ["Paranapanema", "Palmas", "Caiuá", "Rio do Rasto", "Depósitos aluvionares",
                       "Gnaisse", "Corpo d'água continental"],
        "nm_tempo_g": ["Fanerozoico Mesozoica Cretáceo Inferior"] * 2
        + ["Fanerozoico Mesozoica Cretáceo Superior", "Fanerozoico Paleozoica Permiano Médio",
           "Fanerozoico Cenozoica Quaternário Holoceno", "Pré-Cambriano Paleoproterozoico Riaciano",
           None],
    })
    assert geologia.classificar(df).fillna("NA").tolist() == [
        "basalto", "vulcânica ácida", "arenito", "pelito", "sedimentos recentes", "cristalino", "NA"]


def test_matriz_tem_todas_as_classes():
    df = pd.DataFrame({c: [1.0, 2.0] for c in pr.NUMERICAS} | {"geologia": ["basalto", None]})
    X = pr.matriz(df)
    assert [c for c in X if c.startswith("geo=")] == [f"geo={v}" for v in geologia.CLASSES.values()]
    assert X.filter(like="geo=").sum(axis=1).tolist() == [1.0, 0.0]


def test_quantis_cobrem_e_nao_cruzam():
    rng = np.random.default_rng(0)
    n = 1500
    df = pd.DataFrame({c: rng.normal(size=n) for c in pr.NUMERICAS})
    df["geologia"] = "basalto"
    y = pd.Series(2 * df["P_anual"] + rng.normal(size=n))
    grupos = pd.Series(np.arange(n) % 10)
    m, pred = pr.validar(pr.matriz(df), y, grupos, [0.05, 0.5, 0.95], "ph_h2o")
    assert (np.diff(pred, axis=1) >= 0).all()
    assert 0.8 < m["picp"] < 0.97 and m["r2"] > 0.6


def test_log_volta_exato():
    y = pd.Series([0.0, 0.5, 3.0])
    assert np.allclose(pr.destransformar(pr.transformar(y, "al").to_numpy(), "al"), y)
