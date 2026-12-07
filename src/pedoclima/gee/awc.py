"""AWC (cm³/cm³) do asset de polígonos de solo, rasterizado para amostragem em pontos."""

from __future__ import annotations

import ee

from pedoclima.config import carregar_config


def imagem_awc(escala_m: float = 250, raio_preenchimento_m: float = 5000) -> ee.Image:
    """Bandas `awc` (valor do polígono) e `awc_preenchido` (1 se veio de vizinhos).

    Pontos em polígonos sem AWC (área urbana, água, afloramento) recebem a média dos
    polígonos com valor num raio de `raio_preenchimento_m`.
    """
    asset = carregar_config()["balanco_hidrico"]["asset_awc"]
    fc = ee.FeatureCollection(asset).filter(ee.Filter.notNull(["AWC"]))
    awc = fc.reduceToImage(["AWC"], ee.Reducer.first()).rename("awc")
    awc = awc.reproject("EPSG:4326", None, escala_m)
    viz = awc.focalMean(radius=raio_preenchimento_m, kernelType="circle", units="meters")
    preench = awc.mask().Not().And(viz.mask()).rename("awc_preenchido")
    return awc.unmask(viz).addBands(preench.unmask(0)).toFloat()
