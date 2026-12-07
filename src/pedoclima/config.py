"""Leitura da configuração central (config/config.yaml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

RAIZ = Path(__file__).resolve().parents[2]
ARQUIVO_CONFIG = RAIZ / "config" / "config.yaml"


@lru_cache(maxsize=1)
def carregar_config(caminho: str | Path = ARQUIVO_CONFIG) -> dict[str, Any]:
    """Lê o arquivo YAML de configuração."""
    with open(caminho, encoding="utf-8") as f:
        return yaml.safe_load(f)


def caminho(chave: str) -> Path:
    """Retorna o caminho absoluto de uma pasta definida em `caminhos` no config."""
    return RAIZ / carregar_config()["caminhos"][chave]
