"""Leitura, harmonização e controle de qualidade dos dados de solo."""

from pedoclima.soil import soildata
from pedoclima.soil.harmonizacao import media_ponderada_camada

__all__ = ["media_ponderada_camada", "soildata"]
