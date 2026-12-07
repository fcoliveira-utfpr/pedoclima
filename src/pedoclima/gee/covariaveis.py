"""Pilha de covariáveis para o mapeamento digital (etapa 2), numa grade regular de ~1 km.

Clima (BR-DWGD, normais 1991–2020), AWC (ANA), relevo (Copernicus DEM GLO-30, versão 2024_1), textura
0–20 cm (MapBiomas Solo, coleção 4) e frações de uso e cobertura (MapBiomas, coleção 11).
A geologia vem do IBGE e é rasterizada localmente (pedoclima.mapeamento.geologia).

As imagens são baixadas como arrays com `ee.data.computePixels`, em faixas de linhas.
"""

from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import numpy as np

from pedoclima.config import carregar_config
from pedoclima.gee.awc import imagem_awc
from pedoclima.gee.xavier import normais_mensais

MB = "projects/mapbiomas-public/assets/brazil/"
USO_LULC = MB + "lulc/collection11/mapbiomas_brazil_collection11_coverage_v3"
SOLO_PSD = MB + "soil/collection4/mapbiomas_brazil_collection4_soil_psd_{}_fraction_v1"

# Classes do MapBiomas (legenda da coleção 11) agrupadas
CLASSES_USO = {
    "uso_floresta": [3, 4, 5, 6, 49],
    "uso_campo": [11, 12, 50],
    "uso_silvicultura": [9],
    "uso_pastagem": [15],
    "uso_agricultura": [18, 19, 20, 35, 36, 39, 40, 41, 46, 47, 48, 62],
    "uso_mosaico": [21],
}


def grade() -> dict:
    """Grade da área de estudo: transformação afim, dimensões e CRS."""
    cfg = carregar_config()
    lon0, lat0, lon1, lat1 = cfg["area_estudo"]["bbox"]
    r = cfg["mapeamento"]["resolucao_graus"]
    nx, ny = round((lon1 - lon0) / r), round((lat1 - lat0) / r)
    return {"crs": "EPSG:4326", "transform": [r, 0, lon0, 0, -r, lat1], "largura": nx,
            "altura": ny}


def _proj() -> ee.Projection:
    g = grade()
    return ee.Projection(g["crs"], g["transform"])


def clima() -> ee.Image:
    n = normais_mensais()
    meses = [f"{m:02d}" for m in range(1, 13)]
    p = n.select([f"P_{m}" for m in meses])
    eto = n.select([f"ETo_{m}" for m in meses]).reduce(ee.Reducer.sum())
    p_anual = p.reduce(ee.Reducer.sum())
    return ee.Image.cat([
        p_anual.rename("P_anual"),
        eto.rename("ETo_anual"),
        n.select([f"Tmed_{m}" for m in meses]).reduce(ee.Reducer.mean()).rename("Tmed_anual"),
        n.select("Tmin_07").rename("Tmin_jul"),
        p.reduce(ee.Reducer.stdDev()).divide(p_anual.divide(12)).rename("P_cv_mensal"),
        p_anual.subtract(eto).rename("P_menos_ETo"),
    ]).resample("bilinear")


def relevo() -> ee.Image:
    col = ee.ImageCollection("COPERNICUS/DEM/GLO30_2024_1").select("DEM")
    dem = col.mosaic().setDefaultProjection(col.first().projection())
    declive = ee.Terrain.slope(dem)
    agg = ee.Image.cat([dem.rename("altitude"), declive.rename("declividade")]).reduceResolution(
        ee.Reducer.mean(), maxPixels=4096).reproject(_proj())
    tpi = agg.select("altitude").subtract(
        agg.select("altitude").focalMean(5, "square", "pixels")).rename("tpi_5km")
    return agg.addBands(tpi)


def textura() -> ee.Image:
    bandas = []
    for f in ["clay", "sand"]:
        col = ee.ImageCollection(SOLO_PSD.format(f))
        sup = col.filter(ee.Filter.inList("system:index", [f"{f}_fraction_000_010_v1",
                                                           f"{f}_fraction_010_020_v1"]))
        bandas.append(sup.mean().rename({"clay": "argila_mb", "sand": "areia_mb"}[f]))
    return ee.Image.cat(bandas)


def uso(ano: int) -> ee.Image:
    c = ee.Image(USO_LULC).select(f"classification_{ano}")
    fr = [c.remap(v, [1] * len(v), 0).rename(k) for k, v in CLASSES_USO.items()]
    return ee.Image.cat(fr).toFloat().reduceResolution(
        ee.Reducer.mean(), maxPixels=4096).reproject(_proj())


def pilha() -> ee.Image:
    cfg = carregar_config()["mapeamento"]
    awc = imagem_awc().select("awc").reduceResolution(ee.Reducer.mean(), maxPixels=4096)
    return ee.Image.cat([clima(), awc.rename("awc"), relevo(), textura(),
                         uso(cfg["ano_uso"])]).toFloat()


def _faixa(img: ee.Image, linha0: int, n_linhas: int) -> np.ndarray:
    g = grade()
    t = g["transform"]
    req = {
        "expression": img,
        "fileFormat": "NPY",
        "grid": {
            "dimensions": {"width": g["largura"], "height": n_linhas},
            "affineTransform": {"scaleX": t[0], "shearX": 0, "translateX": t[2],
                                "shearY": 0, "scaleY": t[4], "translateY": t[5] + t[4] * linha0},
            "crsCode": g["crs"],
        },
    }
    arr = np.load(io.BytesIO(ee.data.computePixels(req)))
    return np.stack([arr[b].astype("float32") for b in arr.dtype.names])


def baixar(img: ee.Image, linhas_por_faixa: int = 20, max_workers: int = 3,
           cache: Path | None = None, tentativas: int = 4) -> tuple[np.ndarray, list[str]]:
    """Array (bandas, linhas, colunas) da imagem na grade do projeto, em faixas de linhas.

    Cada faixa é gravada em `cache` (se dado) e reaproveitada, para retomar depois de uma
    queda. Faixas que falham são repetidas até `tentativas` vezes. O progresso vai para a
    saída padrão.
    """
    g = grade()
    nomes = img.bandNames().getInfo()
    inicios = list(range(0, g["altura"], linhas_por_faixa))
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def uma(l0: int) -> np.ndarray:
        arq = cache / f"faixa_{l0:05d}.npy" if cache else None
        if arq and arq.exists():
            return np.load(arq)
        for k in range(tentativas):
            try:
                a = _faixa(img, l0, min(linhas_por_faixa, g["altura"] - l0))
                break
            except Exception as e:  # noqa: BLE001 — erros do GEE variam (tempo, cota, rede)
                print(f"  faixa {l0}: tentativa {k + 1} falhou ({str(e)[:80]})", flush=True)
                time.sleep(30 * (k + 1))
        else:
            raise RuntimeError(f"faixa {l0} falhou {tentativas} vezes")
        if arq:
            np.save(arq, a)
        return a

    partes, feitas = {}, 0
    with ThreadPoolExecutor(max_workers) as ex:
        for l0, a in zip(inicios, ex.map(uma, inicios)):
            partes[l0] = a
            feitas += 1
            print(f"  faixas {feitas}/{len(inicios)}", flush=True)
    return np.concatenate([partes[l0] for l0 in inicios], axis=1), nomes


def asset_pilha() -> str:
    return f"{carregar_config()['gee']['pasta_assets']}/covariaveis_sul_1km"


def existe(asset_id: str) -> bool:
    try:
        ee.data.getAsset(asset_id)
        return True
    except ee.EEException:
        return False


def exportar_pilha(esperar_s: int = 30) -> str:
    """Exporta a pilha para um asset (processamento em lote, sem limite de tempo interativo)
    e espera a tarefa terminar. Não refaz se o asset já existir."""
    destino = asset_pilha()
    if existe(destino):
        return destino
    pasta = destino.rsplit("/", 1)[0]
    if not existe(pasta):
        ee.data.createAsset({"type": "FOLDER"}, pasta)
    g = grade()
    lon0, lat0, lon1, lat1 = carregar_config()["area_estudo"]["bbox"]
    tarefa = ee.batch.Export.image.toAsset(
        image=pilha(), description="pedoclima_covariaveis_sul_1km", assetId=destino,
        region=ee.Geometry.Rectangle([lon0, lat0, lon1, lat1], None, False),
        crs=g["crs"], crsTransform=g["transform"], maxPixels=1e10)
    tarefa.start()
    while (estado := tarefa.status()["state"]) in ("UNSUBMITTED", "READY", "RUNNING"):
        time.sleep(esperar_s)
    if estado != "COMPLETED":
        raise RuntimeError(f"Exportação falhou: {tarefa.status()}")
    return destino
