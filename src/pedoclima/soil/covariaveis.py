"""Covariáveis de controle a partir dos campos descritivos do BDSolos.

Material de origem, uso atual e vegetação primária são texto livre; aqui viram classes por
regras de palavras-chave. A ordem das regras importa: a primeira que casa define a classe.
"""

from __future__ import annotations

import re

import pandas as pd

# (classe, padrão) — avaliados em ordem
REGRAS_MATERIAL = [
    ("sedimentos recentes", (r"aluvi|coluvi|quatern|holoc|sediment\w*(?: \w+)? recent|costeir|chu[ií]|"
                            r"guabirotuba|restinga|marinh|lacustr|turf|org[aâ]nic")),
    ("vulcânica ácida", (r"riodac|riol[ií]t|dac[ií]t|vulc[aâ]nicas? [aá]cidas?|[aá]cidas? da "
                        r"(?:forma[cç][aã]o )?serra geral")),
    ("basalto", (r"basalt|diab[aá]s|eruptiv|b[aá]sic|serra geral|s[aã]o bento|andes[ií]t|"
                r"amigdal|gabr")),
    ("cristalino", (r"granit|granod|gn[aá]iss|migmat|xist|filit|quartzit|metam[oó]rf|"
                   r"cristalin|a[cç]ungui|brusque|porongos|[ií]gne|sienit|tonal|milonit|"
                   r"embasamento|m[aá]rmor|calc[aá]rio")),
    ("arenito", (r"arenit|caiu[aá]|botucatu|furnas|pirambóia|piramb[oó]ia|rosário do sul|"
                r"tupanciret|arenos|areia")),
    ("pelito", (r"argilit|folhe\w*h?o|siltit|pelit|lamit|varvit|ritmit|rio bonito|rio do rastro|"
               r"rio do sul|estrada nova|irati|itarar[eé]|ponta grossa|guat[aá]|passa dois|"
               r"tubar[aã]o|serra alta|teresina|palermo|argil|silt|carv[aã]o")),
]

REGRAS_USO = [
    ("reflorestamento", r"reflorest|eucalip|pinus|pinheir|acácia|ac[aá]cia negra"),
    ("lavoura", (r"cultur|lavour|soja|milho|trigo|feij|arroz|caf[eé]|fumo|mandioca|cana|"
                r"rota[cç][aã]o|plantio|algod|amendoim|batat|horta|fruti|pomar|vinh|uva|"
                r"ma[cç][aã]|citr|laranj|cevada|aveia|sorgo|centeio|olericult|erva.mate|pousio|arad|banan")),
    ("nativa", (r"natural|nativ|mata|floresta|capoeir|reserva|campo|vegeta[cç][aã]o|"
               r"caatinga|cerrad|banhad|virgem|sem uso|inculto|abandon|primári|ca[ií]va|samambai")),
    ("pastagem", r"pas?t[ae]gem|pasto|pastoreio|pecu[aá]ri|gado"),
]


def _normal(t: pd.Series) -> pd.Series:
    return t.astype("string").str.lower().str.strip()


def classificar(texto: pd.Series, regras: list[tuple[str, str]]) -> pd.Series:
    """Classe da primeira regra cujo padrão aparece no texto; NA se nenhuma casar."""
    t = _normal(texto)
    out = pd.Series(pd.NA, index=texto.index, dtype="string")
    for classe, padrao in regras:
        casa = out.isna() & t.str.contains(padrao, flags=re.IGNORECASE, regex=True).fillna(False)
        out[casa] = classe
    return out


def material_de_origem(df: pd.DataFrame) -> pd.Series:
    """Classe do material de origem, usando os campos do mais ao menos específico:
    litologia, formação geológica, grupo geológico e material de origem (texto livre)."""
    out = pd.Series(pd.NA, index=df.index, dtype="string")
    for campo in ["litologia", "formacao_geol", "grupo_geol", "material_origem"]:
        if campo in df:
            out = out.fillna(classificar(df[campo], REGRAS_MATERIAL))
    return out.fillna("indeterminado")


def uso(texto: pd.Series) -> pd.Series:
    return classificar(texto, REGRAS_USO).fillna("indeterminado")


def vegetacao(texto: pd.Series) -> pd.Series:
    """Floresta ou campo (fase de vegetação primária)."""
    t = _normal(texto)
    return pd.Series(
        pd.NA, index=texto.index, dtype="string"
    ).mask(t.str.contains("florest").fillna(False), "floresta").mask(
        t.str.contains("campo|cerrado").fillna(False), "campo"
    ).fillna("indeterminado")
