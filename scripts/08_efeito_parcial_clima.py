"""Etapa 1 (H1): quanto da associação clima x química sobrevive aos controles?

Para cada atributo químico (0–20 cm) e cada variável climática, ajusta três modelos com
efeitos padronizados: bruto; + argila; + argila, material de origem e uso. Depois separa a
variância explicada entre clima e controles. Sensibilidade: + Fe2O3 e Ki (0–100 cm), e o
efeito em perfis sob lavoura x vegetação nativa/pastagem.

Entrada: data/interim (scripts 02, 03 e 06). Saída: data/processed/efeito_parcial_*.csv
"""

import pandas as pd

from pedoclima.analise.efeito_parcial import (
    ajustar,
    efeitos,
    log_se_assimetrica,
    padronizar,
    particao_r2,
)
from pedoclima.config import caminho

d = caminho("interim")
solo = pd.read_parquet(d / "bdsolos_sul_0_20cm.parquet")
clima = pd.read_parquet(d / "clima_awc_pontos.parquet")
ind = pd.read_parquet(d / "indices_climaticos_pontos.parquet")
meses = [f"{m:02d}" for m in range(1, 13)]
clima["P_anual"] = clima[[f"P_{m}" for m in meses]].sum(axis=1)
clima["ETo_anual"] = clima[[f"ETo_{m}" for m in meses]].sum(axis=1)
clima["Tmed_anual"] = clima[[f"Tmed_{m}" for m in meses]].mean(axis=1)
df = solo.merge(clima[["id_ponto", "P_anual", "ETo_anual", "Tmed_anual"]], on="id_ponto").merge(
    ind, on="id_ponto")

QUIM = ["ph_h2o", "v_pct", "al", "ctc", "carbono", "p"]
CLIM = ["Tmed_anual", "ETo_anual", "P_anual", "def_mm_z40", "exc_mm_z40", "sdii_mm",
        "veranicos_10d_ano", "freq_seca_spei12", "r_spi3_oni"]
CONTROLE = "argila + C(material_classe) + C(uso_classe)"
MODELOS = {"bruto": "", "+ argila": "argila", "+ argila, material e uso": CONTROLE}

# Classes raras/indeterminadas entram juntas para não gerar coeficientes instáveis
df["material_classe"] = df["material_classe"].replace({"vulcânica ácida": "basalto"})
df["argila"] = padronizar(df["argila"])
for x in CLIM:
    df[x] = padronizar(df[x])

res, part, sens, estr = [], [], [], []
for y in QUIM:
    s = df.dropna(subset=[y, "argila", *CLIM]).copy()
    s = s[(s.material_classe != "indeterminado") & (s.uso_classe != "indeterminado")]
    s[y] = padronizar(log_se_assimetrica(s[y]))
    res.append(efeitos(s, y, CLIM, MODELOS))
    part.append(particao_r2(s, y, " + ".join(CLIM), CONTROLE))

    # Sensibilidade: grau de intemperismo e riqueza em ferro (indicador de basalto)
    si = s.dropna(subset=["fe2o3_0_100", "ki_0_100"]).copy()
    for c in ["fe2o3_0_100", "ki_0_100"]:
        si[c] = padronizar(si[c])
    sens.append(efeitos(si, y, CLIM, {
        "+ argila, material e uso": CONTROLE,
        "+ Fe2O3 e Ki": f"{CONTROLE} + fe2o3_0_100 + ki_0_100"}))

    # O efeito muda entre lavoura (corrigida) e solos sem correção?
    s["lavoura"] = (s.uso_classe == "lavoura").astype(int)
    for x in ["def_mm_z40", "exc_mm_z40", "ETo_anual"]:
        m = ajustar(s, f"{y} ~ {x} * lavoura + argila + C(material_classe)")
        estr.append({"y": y, "x": x, "beta_sem_lavoura": m.params[x],
                     "beta_lavoura": m.params[x] + m.params[f"{x}:lavoura"],
                     "p_interacao": m.pvalues[f"{x}:lavoura"], "n": int(m.nobs)})

res, part = pd.concat(res), pd.DataFrame(part)
sens, estr = pd.concat(sens), pd.DataFrame(estr)

out = caminho("processed")
out.mkdir(parents=True, exist_ok=True)
for nome, t in [("efeitos", res), ("particao_r2", part), ("sensibilidade", sens),
                ("lavoura", estr)]:
    t.to_csv(out / f"efeito_parcial_{nome}.csv", index=False)

pd.set_option("display.width", 200)
tab = res.pivot_table(index=["y", "x"], columns="modelo", values="beta").round(2)
print(tab[list(MODELOS)].to_string())
print(part.round(3).to_string(index=False))
print(sens.pivot_table(index=["y", "x"], columns="modelo", values="beta").round(2).to_string())
print(estr.round(3).to_string(index=False))
