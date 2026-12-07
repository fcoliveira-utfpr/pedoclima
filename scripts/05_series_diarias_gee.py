"""Extrai do GEE as séries diárias do BR-DWGD (P e ETo) nas células dos pontos e publica no
release `dados-gee-v1`. Nada fica na máquina: os arquivos locais são apagados após o envio.
"""

import tempfile
from pathlib import Path

import pandas as pd

from pedoclima.config import caminho, carregar_config
from pedoclima.gee import inicializar
from pedoclima.gee.series import celulas, extrair_diario
from pedoclima.releases import publicar

cfg = carregar_config()["clima"]
inicializar()

pontos = pd.read_parquet(caminho("interim") / "bdsolos_sul_0_20cm.parquet")[["id_ponto", "lon", "lat"]]
cel, ids = celulas(pontos)
pontos["id_celula"] = ids

tmp = Path(tempfile.mkdtemp())
arquivos = []
pontos.to_parquet(tmp / "pontos_celulas.parquet", index=False)
cel.to_parquet(tmp / "celulas.parquet", index=False)
arquivos += [tmp / "pontos_celulas.parquet", tmp / "celulas.parquet"]

for var, fim in [("P", cfg["serie_fim_p"]), ("ETo", cfg["serie_fim_eto"])]:
    serie = extrair_diario(var, cfg["serie_inicio"], fim, cel)
    print(f"{var}: {serie.shape}, {serie.index[0].date()} a {serie.index[-1].date()}, "
          f"NaN: {int(serie.isna().sum().sum())}")
    arq = tmp / f"diario_{var}.parquet"
    serie.reset_index(names="data").to_parquet(arq, index=False, compression="zstd")
    arquivos.append(arq)

notas = (
    "Séries diárias do BR-DWGD (Xavier et al., 2022, doi:10.1002/joc.7731, CC BY 4.0) extraídas "
    "no Google Earth Engine (catálogo comunitário sat-io) nas células de 0,1° que contêm os "
    "perfis de solo do projeto. `diario_P.parquet` (1961–2022) e `diario_ETo.parquet` "
    "(1961-01 a 2020-07): linhas = datas, colunas = id_celula. `celulas.parquet`: centro de "
    "cada célula. `pontos_celulas.parquet`: célula de cada perfil. Gerado por "
    "scripts/05_series_diarias_gee.py."
)
publicar(arquivos, "dados-gee-v1", "Séries diárias do GEE v1", notas)
for a in arquivos:
    a.unlink()
print("Publicado em dados-gee-v1:", [a.name for a in arquivos])
