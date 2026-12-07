"""URLs das fontes de dados. Os dados brutos ficam em Releases do GitHub e são lidos
diretamente pela URL, sem cópia local."""

from __future__ import annotations

from pedoclima.config import carregar_config


def url(nome: str) -> str:
    """URL de uma fonte definida em `fontes` no config (arquivo do release ou URL completa)."""
    f = carregar_config()["fontes"]
    valor = f[nome]
    return valor if valor.startswith("http") else f"{f['release']}/{valor}"


def url_gee(arquivo: str) -> str:
    """URL de um arquivo do release com as séries extraídas do GEE."""
    return f"{carregar_config()['fontes']['release_gee']}/{arquivo}"
