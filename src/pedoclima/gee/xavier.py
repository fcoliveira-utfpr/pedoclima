"""Normais mensais a partir dos dados diários do BR-DWGD (Xavier et al., 2022) no GEE.

Os valores do catálogo estão empacotados como inteiros: valor = bruto × escala + deslocamento.
A normal de cada mês é a média diária no período × número médio de dias do mês (totais de
P e ETo) ou a média diária (temperaturas), o que tolera anos incompletos.
"""

from __future__ import annotations

import ee

from pedoclima.config import carregar_config

# variável: (coleção, escala, deslocamento, agregação mensal)
VARIAVEIS = {
    "P": ("PR", 0.006866665, 225.0, "soma"),
    "ETo": ("ET", 0.051181102, 0.0, "soma"),
    "Tmax": ("TMAX", 0.001068148, 15.0, "media"),
    "Tmin": ("TMIN", 0.001068148, 15.0, "media"),
}
DIAS_MEDIOS = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _diaria(var: str) -> ee.ImageCollection:
    cfg = carregar_config()["clima"]
    nome, escala, desloc, _ = VARIAVEIS[var]
    col = ee.ImageCollection(f"{cfg['colecao']}/{nome}").filterDate(cfg["inicio"], cfg["fim"])
    return col.map(lambda i: i.multiply(escala).add(desloc).copyProperties(i, ["system:time_start"]))


def normais_mensais() -> ee.Image:
    """Imagem com bandas P_01..P_12, ETo_01..12, Tmax_01..12, Tmin_01..12 e Tmed_01..12.

    Pixels sem dado na borda da grade (litoral) são preenchidos pela média dos vizinhos.
    """
    bandas = []
    for var, (_, _, _, agg) in VARIAVEIS.items():
        col = _diaria(var)
        for m in range(1, 13):
            media = col.filter(ee.Filter.calendarRange(m, m, "month")).mean()
            img = media.multiply(DIAS_MEDIOS[m - 1]) if agg == "soma" else media
            bandas.append(img.rename(f"{var}_{m:02d}"))
    img = ee.Image.cat(bandas)
    tmed = [
        img.select(f"Tmax_{m:02d}").add(img.select(f"Tmin_{m:02d}")).divide(2).rename(f"Tmed_{m:02d}")
        for m in range(1, 13)
    ]
    img = img.addBands(ee.Image.cat(tmed))
    vizinhos = img.focalMean(radius=2, kernelType="square", units="pixels")
    return img.unmask(vizinhos).toFloat()
