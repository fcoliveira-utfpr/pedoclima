"""Índices de chuva (SPI, SPEI, veranicos, chuva provável), teleconexão ENSO (ONI, MEI) e
balanço hídrico diário por profundidade z, a partir das séries diárias do release dados-gee-v1.

Saída: data/interim/indices_climaticos_pontos.parquet (uma linha por perfil).
"""

import pandas as pd

from pedoclima.climate import awc_para_dta, cad_de_dta
from pedoclima.climate.enso import mei, oni
from pedoclima.climate.indices import balanco_diario, indices_chuva
from pedoclima.config import caminho, carregar_config
from pedoclima.fontes import url_gee

cfg = carregar_config()
ANOS = tuple(cfg["clima"]["anos_estatisticas"])
ZS = cfg["balanco_hidrico"]["z_raiz_cm"]

P = pd.read_parquet(url_gee("diario_P.parquet")).set_index("data")
ETO = pd.read_parquet(url_gee("diario_ETo.parquet")).set_index("data")
pontos = pd.read_parquet(url_gee("pontos_celulas.parquet"))
clima = pd.read_parquet(caminho("interim") / "clima_awc_pontos.parquet")[["id_ponto", "awc"]]
solo = pd.read_parquet(caminho("interim") / "bdsolos_sul_0_20cm.parquet")[["id_ponto", "ano_coleta"]]
pontos = pontos.merge(clima, on="id_ponto").merge(solo, on="id_ponto")
pontos["dta_mm_cm"] = awc_para_dta(pontos["awc"])
ONI, MEI = oni(), mei()




def por_ponto(r) -> dict:
    out = {"id_ponto": r.id_ponto}
    for z in ZS:
        bh = balanco_diario(P[r.id_celula], ETO[r.id_celula], float(cad_de_dta(r.dta_mm_cm, z)), ANOS)
        out |= {f"{k}_z{z}": v for k, v in bh.items()}
    return out


if __name__ == "__main__":
    cel = {c: indices_chuva(P[c], ETO[c], ANOS, ONI, MEI) for c in pontos["id_celula"].unique()}
    ind = pd.DataFrame.from_dict(cel, orient="index").rename_axis("id_celula").reset_index()
    bh = pd.DataFrame([por_ponto(r) for r in pontos.itertuples()])

    # ENSO no ano de coleta (média do ONI/MEI nos 12 meses do ano)
    oni_ano, mei_ano = ONI.groupby(ONI.index.year).mean(), MEI.groupby(MEI.index.year).mean()
    pontos["oni_ano_coleta"] = pontos["ano_coleta"].map(oni_ano)
    pontos["mei_ano_coleta"] = pontos["ano_coleta"].map(mei_ano)

    saida = (pontos[["id_ponto", "id_celula", "oni_ano_coleta", "mei_ano_coleta"]]
             .merge(ind, on="id_celula").merge(bh, on="id_ponto"))
    saida.to_parquet(caminho("interim") / "indices_climaticos_pontos.parquet", index=False)

    print(f"Pontos: {len(saida)} | células: {len(ind)} | período: {ANOS}")
    cols = ["freq_seca_spi12", "freq_seca_spei12", "r_spi3_oni", "r_spi3_mei", "veranicos_10d_ano",
            "veranico_max_medio_d", "dias_chuva_ano", "sdii_mm", "p_anual_provavel75_mm"]
    print(saida[cols].describe().T[["mean", "min", "50%", "max"]].round(2))
    zcols = [f"def_mm_z{z}" for z in ZS] + [f"exc_mm_z{z}" for z in ZS] + [f"dias_isna_lt05_z{z}" for z in ZS]
    print(saida[zcols].describe().T[["mean", "min", "50%", "max"]].round(1))
