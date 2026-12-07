"""Etapa 2: pilha de covariáveis em grade de ~1 km para o Sul e amostragem nos pontos.

1. Baixa do GEE clima, AWC, relevo, textura e uso (pedoclima.gee.covariaveis) em faixas,
   com cache temporário; usa o asset projects/fcoliveira/assets/pedoclima/covariaveis_sul_1km
   se a exportação em lote já o tiver gerado.
2. Baixa a geologia 1:250.000 do IBGE para uma pasta temporária e rasteriza as classes.
3. Máscara das UFs (PR, SC, RS).
4. Grava o GeoTIFF numa pasta temporária, publica no release `covariaveis-v1` e apaga.
5. Amostra a pilha nos perfis do BDSolos e nos pontos do SoilData que não repetem perfis
   do BDSolos (> 1 km de distância) -> data/interim/pontos_mapeamento.parquet

Uso: uv run --extra gee --extra spatial python scripts/12_covariaveis_mapa.py
"""

import tempfile
import time
import urllib.request
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import pyogrio
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine, rowcol
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from pedoclima.config import caminho, carregar_config
from pedoclima.figuras import contorno_uf
from pedoclima.gee import covariaveis as cv
from pedoclima.gee import inicializar
from pedoclima.mapeamento import geologia
from pedoclima.releases import publicar

cfg = carregar_config()
g = cv.grade()
T = Affine(*g["transform"])
forma = (g["altura"], g["largura"])
tmp = Path(tempfile.mkdtemp(prefix="pedoclima_cov_"))

# 1. GEE ------------------------------------------------------------------------------------
inicializar()
t0 = time.time()
# Se a exportação em lote (cv.exportar_pilha) já gerou o asset, baixa dele (rápido); senão
# calcula interativamente em faixas, com cache para retomar se cair.
asset = cv.asset_pilha()
img = ee.Image(asset) if cv.existe(asset) else cv.pilha()
cache = Path(tempfile.gettempdir()) / "pedoclima_cov_faixas"
arr, nomes = cv.baixar(img, cache=cache)
print(f"GEE: {arr.shape} em {time.time() - t0:.0f} s")

# 2. Geologia IBGE ----------------------------------------------------------------------------
zip_geol = tmp / "geol_area.zip"
urllib.request.urlretrieve(cfg["mapeamento"]["geologia_ibge"], zip_geol)
gdf = pyogrio.read_dataframe(f"/vsizip/{zip_geol}/geol_area.shp", bbox=tuple(cfg["area_estudo"]["bbox"]),
                             columns=["nm_tp_roc", "nm_stp_roc", "nm_unidade", "nm_tempo_g"])
geol = geologia.rasterizar(gdf, g["transform"], g["largura"], g["altura"]).astype("float32")
zip_geol.unlink()

# 3. Máscara das UFs ---------------------------------------------------------------------------
polis = [Polygon(anel) for uf in cfg["area_estudo"]["ufs"] for anel in contorno_uf(uf)]
mascara = rasterize(((p, 1) for p in polis), out_shape=forma, transform=T, fill=0,
                    dtype="uint8").astype(bool)

geol[geol == 0] = np.nan
pilha = np.concatenate([arr, geol[None]], axis=0)
nomes = [*nomes, "geologia"]
pilha[:, ~mascara] = np.nan

# 4. GeoTIFF -> release ----------------------------------------------------------------------
tif = tmp / "covariaveis_sul_1km.tif"
with rasterio.open(tif, "w", driver="GTiff", height=forma[0], width=forma[1],
                   count=len(nomes), dtype="float32", crs="EPSG:4326", transform=T,
                   nodata=np.nan, compress="deflate", predictor=3, tiled=True) as dst:
    dst.write(pilha)
    for i, n in enumerate(nomes, start=1):
        dst.set_band_description(i, n)
    dst.update_tags(geologia_classes=str(geologia.CLASSES), ano_uso=cfg["mapeamento"]["ano_uso"])
print(f"GeoTIFF: {tif.stat().st_size / 1e6:.1f} MB, bandas: {nomes}")

notas = (
    "Covariáveis do mapeamento digital (grade 0,01°, ~1 km, EPSG:4326), região Sul.\n\n"
    "Bandas: " + ", ".join(nomes) + ".\n\n"
    "Fontes: BR-DWGD (Xavier et al., 2022), normais 1991–2020; AWC ANA/UFPR (2021); "
    "Copernicus DEM GLO-30 (2024_1); MapBiomas Solo coleção 4 (argila e areia 0–20 cm, %); "
    f"MapBiomas coleção 11 ({cfg['mapeamento']['ano_uso']}, frações de uso); "
    "geologia IBGE/BDIA 1:250.000 (versão 2026), classes " + str(geologia.CLASSES) + ".\n\n"
    "Gerado por scripts/12_covariaveis_mapa.py."
)
publicar([tif], "covariaveis-v1", "Covariáveis do mapeamento (1 km)", notas)

# 5. Amostragem nos pontos -------------------------------------------------------------------
solo = pd.read_parquet(caminho("interim") / "bdsolos_sul_0_20cm.parquet")
sd = pd.read_parquet(caminho("interim") / "soildata_sul_0_20cm.parquet")
bds = solo[["id_ponto", "lon", "lat", "ano_coleta", "trabalho", "ph_h2o", "v_pct", "ctc", "al",
            "uso_classe"]].assign(fonte="bdsolos")
sd = sd.rename(columns={"coord_x": "lon", "coord_y": "lat", "data_ano": "ano_coleta",
                        "ph": "ph_h2o", "dataset_id": "trabalho"})
dist, _ = cKDTree(bds[["lon", "lat"]].to_numpy()).query(sd[["lon", "lat"]].to_numpy())
sd = sd[dist > 0.01][["id_ponto", "lon", "lat", "ano_coleta", "trabalho", "ph_h2o", "ctc"]]
pontos = pd.concat([bds, sd.assign(fonte="soildata")], ignore_index=True)

lin, col = rowcol(T, pontos["lon"].to_numpy(), pontos["lat"].to_numpy())
lin, col = np.asarray(lin), np.asarray(col)
dentro = (lin >= 0) & (lin < forma[0]) & (col >= 0) & (col < forma[1])
vals = np.full((len(pontos), len(nomes)), np.nan, dtype="float32")
vals[dentro] = pilha[:, lin[dentro], col[dentro]].T
pontos = pd.concat([pontos, pd.DataFrame(vals, columns=nomes)], axis=1)
pontos["geologia"] = pontos["geologia"].map(geologia.CLASSES)
pontos = pontos.dropna(subset=["P_anual"])
saida = caminho("interim") / "pontos_mapeamento.parquet"
pontos.to_parquet(saida, index=False)

tif.unlink()
tmp.rmdir()
for f in cache.glob("*.npy"):
    f.unlink()
cache.rmdir()
print(f"Pontos: {len(pontos)} ({pontos.fonte.value_counts().to_dict()}) -> {saida}")
print(pontos[["ph_h2o", "v_pct", "ctc", "al"]].notna().groupby(pontos.fonte).sum())
