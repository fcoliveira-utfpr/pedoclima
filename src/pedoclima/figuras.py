"""Estilo e utilitários de figuras (matplotlib) para mapas e análises exploratórias."""

from __future__ import annotations

import json
import urllib.request
from functools import cache
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from pedoclima.config import caminho

TEXTO = "#191919"
TEXTO_2 = "#666666"
GRADE = "#e6e6e6"
COR_1 = "#257de0"  # série única
COR_2 = "#f47230"  # segunda série

# Sequencial (magnitude): um matiz, claro -> escuro
SEQ = LinearSegmentedColormap.from_list(
    "pedoclima_seq",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
# Divergente (polaridade): azul <-> cinza neutro <-> vermelho
DIV = LinearSegmentedColormap.from_list(
    "pedoclima_div",
    ["#0e3d7e", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#9c1c1d"],
)

UF_IBGE = {"PR": 41, "SC": 42, "RS": 43}


def estilo() -> None:
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 9,
        "axes.edgecolor": TEXTO_2,
        "axes.labelcolor": TEXTO,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.6,
        "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2,
        "text.color": TEXTO,
        "legend.frameon": False,
    })


@cache
def contorno_uf(uf: str) -> list[list[tuple[float, float]]]:
    """Anéis externos do limite da UF (malha do IBGE, qualidade mínima)."""
    url = (f"https://servicodados.ibge.gov.br/api/v3/malhas/estados/{UF_IBGE[uf]}"
           "?formato=application/vnd.geo+json&qualidade=minima")
    with urllib.request.urlopen(url, timeout=60) as r:
        gj = json.load(r)
    aneis = []
    for f in gj["features"]:
        g = f["geometry"]
        polis = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        aneis += [p[0] for p in polis]
    return aneis


def base_mapa(ax, ufs=("PR", "SC", "RS")) -> None:
    """Desenha os limites das UFs e ajusta o eixo para mapa."""
    for uf in ufs:
        for anel in contorno_uf(uf):
            x, y = zip(*anel)
            ax.plot(x, y, color=TEXTO_2, lw=0.6, zorder=1)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def salvar(fig, nome: str) -> Path:
    """Salva em figuras/<nome>.png e fecha a figura."""
    destino = caminho("figuras") / f"{nome}.png"
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino)
    plt.close(fig)
    return destino
