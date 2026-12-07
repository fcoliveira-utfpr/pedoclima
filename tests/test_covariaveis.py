import numpy as np
import pandas as pd

from pedoclima.analise.efeito_parcial import efeitos, particao_r2
from pedoclima.soil import covariaveis


def test_material_prioriza_litologia_e_usa_formacao():
    df = pd.DataFrame({
        "litologia": ["Basalto amigdalóide", None, None, None],
        "formacao_geol": [None, "Formação Rio do Rastro", None, None],
        "grupo_geol": [None, None, None, None],
        "material_origem": ["arenito", "x", "Sedimentos costeiros recentes.", "rochas acima"],
    })
    assert covariaveis.material_de_origem(df).tolist() == [
        "basalto", "pelito", "sedimentos recentes", "indeterminado"]


def test_uso_nativa_antes_de_pastagem_e_lavoura():
    t = pd.Series(["Pastagem natural.", "patagem.", "Rotação trigo/soja.", "Capoeira", None])
    assert covariaveis.uso(t).tolist() == [
        "nativa", "pastagem", "lavoura", "nativa", "indeterminado"]


def test_efeito_some_quando_confundidor_entra():
    rng = np.random.default_rng(0)
    n = 400
    z = rng.normal(size=n)                    # confundidor (ex.: basalto)
    x = z + 0.3 * rng.normal(size=n)          # clima correlacionado com z
    y = z + 0.5 * rng.normal(size=n)          # y depende só de z
    df = pd.DataFrame({"y": y, "x": x, "z": z, "trabalho": np.arange(n) % 20})
    r = efeitos(df, "y", ["x"], {"bruto": "", "controle": "z"}).set_index("modelo")
    assert r.loc["bruto", "beta"] > 0.5
    assert abs(r.loc["controle", "beta"]) < 0.15
    p = particao_r2(df, "y", "x", "z")
    assert p["so_clima"] < 0.02 < p["compartilhada"]
