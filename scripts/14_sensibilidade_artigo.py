"""Sensibilidades pedidas para o artigo 1 (efeito do clima na acidez da camada de 0 a 20 cm).

1. Autocorrelação espacial (I de Moran, 8 vizinhos) dos atributos e dos resíduos do modelo
   completo com a ETo.
2. Mediação pelo carbono orgânico: ETo -> C orgânico -> pH, V, Al³⁺ (bootstrap por levantamento).
3. Só vegetação nativa e nativa + pastagem (solos sem calagem esperada).
5. Robustez espacial do efeito da ETo: erros agrupados por bloco espacial de 1° e modelo com
   tendência espacial quadrática em longitude e latitude.
4. Clima de 1961 a 1990 (mais próximo das coletas, mediana em 1980) em vez de 1991 a 2020,
   com a ETo anual e o balanço hídrico diário (z = 40 cm) recalculados das séries diárias.

Entrada: data/interim e release dados-gee-v1. Saída: data/processed/sensibilidade_*.csv
"""

import pandas as pd

from pedoclima.analise.base import carregar
from pedoclima.analise.efeito_parcial import (
    ajustar,
    efeitos,
    log_se_assimetrica,
    mediacao,
    moran_i,
    padronizar,
)
from pedoclima.analise.ml import blocos_espaciais
from pedoclima.climate import cad_de_dta
from pedoclima.climate.indices import balanco_diario
from pedoclima.config import caminho
from pedoclima.fontes import url_gee

Y = ["ph_h2o", "v_pct", "al"]
CONTROLE = "argila + C(material_classe) + C(uso_classe)"
ANOS_ANTIGOS = (1962, 1990)  # 1961 entra como ano de aquecimento do armazenamento

df = carregar()

# 4 (preparo). Clima 1961–1990 a partir das séries diárias -----------------------------------
P = pd.read_parquet(url_gee("diario_P.parquet")).set_index("data")
ETO = pd.read_parquet(url_gee("diario_ETo.parquet")).set_index("data")
pc = pd.read_parquet(url_gee("pontos_celulas.parquet")).merge(
    df[["id_ponto", "dta_mm_cm"]], on="id_ponto")
per = slice(f"{ANOS_ANTIGOS[0] - 1}-01-01", f"{ANOS_ANTIGOS[1]}-12-31")
eto_ano = ETO.loc[per].groupby(ETO.loc[per].index.year).sum().mean()
p_ano = P.loc[per].groupby(P.loc[per].index.year).sum().mean()
antigo = []
for r in pc.itertuples():
    bh = balanco_diario(P[r.id_celula], ETO[r.id_celula], float(cad_de_dta(r.dta_mm_cm, 40)),
                        ANOS_ANTIGOS)
    antigo.append({"id_ponto": r.id_ponto, "ETo_anual_6190": eto_ano[r.id_celula],
                   "P_anual_6190": p_ano[r.id_celula], "def_mm_z40_6190": bh["def_mm"],
                   "exc_mm_z40_6190": bh["exc_mm"]})
df = df.merge(pd.DataFrame(antigo), on="id_ponto", how="left")
concord = {c: df[[c, f"{c}_6190"]].corr().iat[0, 1]
           for c in ["ETo_anual", "P_anual", "def_mm_z40", "exc_mm_z40"]}

CLIM = ["ETo_anual", "def_mm_z40", "exc_mm_z40", "P_anual",
        "ETo_anual_6190", "def_mm_z40_6190", "exc_mm_z40_6190", "P_anual_6190"]
df["argila"] = padronizar(df["argila"])
for c in CLIM:
    df[c] = padronizar(df[c])

moran, med, nativa, antigo_ef, espacial = [], [], [], [], []
df["bloco_1g"] = blocos_espaciais(df["lon"], df["lat"], 1.0)
df["x_lon"], df["x_lat"] = padronizar(df["lon"]), padronizar(df["lat"])
TENDENCIA = "x_lon + x_lat + I(x_lon**2) + I(x_lat**2) + x_lon:x_lat"
for y in Y:
    s = df.dropna(subset=[y, "argila", "carbono", *CLIM]).copy()
    s = s[(s.material_classe != "indeterminado") & (s.uso_classe != "indeterminado")]
    s[y] = padronizar(log_se_assimetrica(s[y]))
    s["carbono_z"] = padronizar(log_se_assimetrica(s["carbono"]))

    # 1. Moran: atributo bruto e resíduo do modelo completo com a ETo
    m = ajustar(s, f"{y} ~ ETo_anual + {CONTROLE}")
    for nome, v in [("atributo", s[y]), ("resíduo do modelo completo", m.resid)]:
        moran.append({"y": y, "serie": nome, "n": len(s),
                      **moran_i(v.to_numpy(), s.lon.to_numpy(), s.lat.to_numpy())})

    # 2. Mediação pelo C orgânico
    med.append(mediacao(s, y, "ETo_anual", "carbono_z", CONTROLE))

    # 3. Solos sem calagem esperada
    for nome, usos in [("nativa", ["nativa"]), ("nativa + pastagem", ["nativa", "pastagem"])]:
        sn = s[s.uso_classe.isin(usos)]
        r = efeitos(sn, y, ["ETo_anual", "def_mm_z40", "exc_mm_z40"],
                    {nome: "argila + C(material_classe)"})
        nativa.append(r)

    # 5. Robustez espacial
    for nome, f, grupo in [
        ("erros por levantamento", f"{y} ~ ETo_anual + {CONTROLE}", "trabalho"),
        ("erros por bloco de 1°", f"{y} ~ ETo_anual + {CONTROLE}", "bloco_1g"),
        ("+ tendência espacial", f"{y} ~ ETo_anual + {CONTROLE} + {TENDENCIA}", "bloco_1g"),
    ]:
        me = ajustar(s, f, grupo)
        ic = me.conf_int().loc["ETo_anual"]
        mi = moran_i(me.resid.to_numpy(), s.lon.to_numpy(), s.lat.to_numpy(), permutacoes=499)
        espacial.append({"y": y, "modelo": nome, "beta": me.params["ETo_anual"], "ic_inf": ic[0],
                         "ic_sup": ic[1], "p": me.pvalues["ETo_anual"],
                         "moran_residuo": mi["moran_i"], "n": int(me.nobs)})

    # 4. Clima 1961–1990 no modelo completo
    antigo_ef.append(efeitos(s, y, ["ETo_anual", "ETo_anual_6190", "def_mm_z40",
                                    "def_mm_z40_6190", "exc_mm_z40_6190", "P_anual_6190"],
                             {"completo": CONTROLE}))

moran, med, espacial = pd.DataFrame(moran), pd.DataFrame(med), pd.DataFrame(espacial)
nativa, antigo_ef = pd.concat(nativa), pd.concat(antigo_ef)
out = caminho("processed")
for nome, t in [("moran", moran), ("mediacao", med), ("nativa", nativa),
                ("clima_1961_1990", antigo_ef), ("espacial", espacial)]:
    t.to_csv(out / f"sensibilidade_{nome}.csv", index=False)

pd.set_option("display.width", 200)
print("Correlação 1991–2020 x 1961–1990 (pontos):", {k: round(v, 3) for k, v in concord.items()})
print(moran.round(3).to_string(index=False))
print(med.round(3).to_string(index=False))
print(nativa[["y", "x", "modelo", "beta", "ic_inf", "ic_sup", "p", "n"]].round(3).to_string(index=False))
print(antigo_ef[["y", "x", "beta", "ic_inf", "ic_sup", "p", "n"]].round(3).to_string(index=False))
print(espacial.round(3).to_string(index=False))
