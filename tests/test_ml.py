import numpy as np
import pandas as pd

from pedoclima.analise import ml


def test_blocos_espaciais():
    b = ml.blocos_espaciais(pd.Series([-50.2, -50.9, -49.1]), pd.Series([-25.5, -25.1, -25.5]))
    assert b.iat[0] == b.iat[1] != b.iat[2]


def test_importancia_soma_onehot_e_normaliza():
    sv = pd.DataFrame({"t": [1.0, -1.0], "uso=a": [0.5, -0.5], "uso=b": [-0.5, 0.5]})
    imp = ml.importancia_por_bloco(sv, {"clima": ["t"], "uso": ["uso"]})
    assert imp["uso"] == 0 and np.isclose(imp.sum(), 1)


def test_shap_soma_igual_previsao_menos_base():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200)})
    y = 2 * X["a"] + rng.normal(scale=0.1, size=200)
    sv = ml.shap(X, y)
    assert sv["a"].abs().mean() > 5 * sv["b"].abs().mean()
