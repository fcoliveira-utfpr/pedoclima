"""Base analítica: química 0–20 cm + covariáveis do perfil + clima e índices por ponto."""

from __future__ import annotations

import pandas as pd

from pedoclima.config import caminho

QUIM = ["ph_h2o", "v_pct", "al", "ctc", "carbono", "p"]
CLIM = ["Tmed_anual", "ETo_anual", "P_anual", "def_mm_z40", "exc_mm_z40", "sdii_mm",
        "veranicos_10d_ano", "freq_seca_spei12", "r_spi3_oni"]


def carregar() -> pd.DataFrame:
    """Junta as saídas dos scripts 02, 03 e 06 (data/interim) por `id_ponto`."""
    d = caminho("interim")
    solo = pd.read_parquet(d / "bdsolos_sul_0_20cm.parquet")
    clima = pd.read_parquet(d / "clima_awc_pontos.parquet")
    ind = pd.read_parquet(d / "indices_climaticos_pontos.parquet")
    meses = [f"{m:02d}" for m in range(1, 13)]
    clima["P_anual"] = clima[[f"P_{m}" for m in meses]].sum(axis=1)
    clima["ETo_anual"] = clima[[f"ETo_{m}" for m in meses]].sum(axis=1)
    clima["Tmed_anual"] = clima[[f"Tmed_{m}" for m in meses]].mean(axis=1)
    df = solo.merge(clima[["id_ponto", "P_anual", "ETo_anual", "Tmed_anual", "dta_mm_cm"]],
                    on="id_ponto").merge(ind, on="id_ponto")
    # Classe rara (n = 8) somada ao basalto, também da Formação Serra Geral
    df["material_classe"] = df["material_classe"].replace({"vulcânica ácida": "basalto"})
    return df
