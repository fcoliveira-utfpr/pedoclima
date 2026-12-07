"""Leitura do BDSolos (Embrapa), publicado no Redape: doi:10.48432/DDBVFO (CC BY-NC 4.0).

O arquivo é lido direto do release do GitHub (ver `fontes` no config).

Uma linha por horizonte. Coordenadas em graus/minutos/segundos ou em UTM SAD69 (rotuladas
"Policônica" no arquivo, mas com valores de UTM); o fuso é escolhido pelo município.
Valores abaixo do limite de detecção ("<1") viram metade do limite, com a coluna
`<var>_ld` = True indicando o caso.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pedoclima.fontes import url

# Coluna original -> nome curto
COLUNAS = {
    "Código Trabalho": "trabalho",
    "Título do Trabalho": "titulo",
    "Código PA": "perfil",
    "Data da Coleta": "data_coleta",
    "Tipo": "tipo",
    "Uso Atual": "uso_atual",
    "Material de Origem": "material_origem",
    "Litologia": "litologia",
    "Grupo Geológico": "grupo_geol",
    "Formação Geológica": "formacao_geol",
    "Fase de Vegetação Primária": "vegetacao_primaria",
    "Fase de Relevo": "relevo",
    "Atividade da argila": "atividade_argila",
    "UF": "uf",
    "Município": "municipio",
    "Altitude (m)": "altitude",
    "Datum": "datum",
    "Classificação Atual": "sibcs",
    "Classe de Solos Nível 1": "ordem",
    "Classe de Solos Nível 2": "subordem",
    "Classe de drenagem": "drenagem",
    "Símbolo Horizonte": "horizonte",
    "Profundidade Superior": "topo_cm",
    "Profundidade Inferior": "base_cm",
    "Composição Granulométrica da terra fina - Areia Total (g/Kg)": "areia",
    "Composição Granulométrica da terra fina - Silte (g/Kg)": "silte",
    "Composição Granulométrica da terra fina - Argila (g/Kg)": "argila",
    "pH - H2O": "ph_h2o",
    "pH - KCl": "ph_kcl",
    "pH - CaCl2": "ph_cacl2",
    "Complexo Sortivo - Cálcio (cmolc/kg)": "ca",
    "Complexo Sortivo - Magnésio": "mg",
    "Complexo Sortivo - Ca + Mg": "ca_mg",
    "Complexo Sortivo - Potássio": "k",
    "Complexo Sortivo - Sódio": "na",
    "Complexo Sortivo - Valor S (Ca2++Mg2++K++Na+)": "sb",
    "Complexo Sortivo - Hidrogênio (H+)": "h",
    "Complexo Sortivo - Alumínio Trocável (Al3+)": "al",
    "Complexo Sortivo - Valor T (S+H++Al3+)": "ctc",
    "Complexo Sortivo - Valor V &Delta; Saturação por Bases (100. S/T)%": "v_pct",
    "Complexo Sortivo - Saturação por Alumínio (100. Al3+/S+Al3+)%": "m_pct",
    "Fósforo assimilável (mg/kg)": "p",
    "Carbono orgânico": "carbono",
    "Nitrogênio total": "n_total",
    "Ataque sulfúrico - SiO2": "sio2",
    "Ataque sulfúrico - Al2O3": "al2o3",
    "Ataque sulfúrico - Fe2O3": "fe2o3",
    "Ataque sulfúrico - SiO2 / Al2O3 (Ki)": "ki",
    "Ataque sulfúrico - SiO2 / R2O3 (Kr)": "kr",
}

NUMERICAS = [
    "altitude", "topo_cm", "base_cm", "areia", "silte", "argila", "ph_h2o", "ph_kcl",
    "ph_cacl2", "ca", "mg", "ca_mg", "k", "na", "sb", "h", "al", "ctc", "v_pct", "m_pct",
    "p", "carbono", "n_total", "sio2", "al2o3", "fe2o3", "ki", "kr",
]

UFS_VALIDAS = {
    "AC", "AL", "AM", "AP", "BA", "CE", "DF", "ES", "GO", "MA", "MG", "MS", "MT", "PA", "PB",
    "PE", "PI", "PR", "RJ", "RN", "RO", "RR", "RS", "SC", "SE", "SP", "TO",
}


def _numero(s: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Converte texto em número; '<x' vira x/2. Retorna (valores, abaixo_do_limite)."""
    t = s.astype("string").str.strip().str.replace(",", ".", regex=False)
    ld = t.str.startswith("<").fillna(False)
    v = pd.to_numeric(t.str.lstrip("<").str.strip(), errors="coerce").astype(float)
    v = v.where(~ld, v / 2)
    return v, ld.astype(bool)


def _dms(graus: pd.Series, minutos: pd.Series, segundos: pd.Series) -> pd.Series:
    g = pd.to_numeric(graus, errors="coerce").abs()
    m = pd.to_numeric(minutos, errors="coerce").fillna(0)
    s = pd.to_numeric(segundos, errors="coerce").fillna(0)
    return g + m / 60 + s / 3600


def _normalizar(nome: pd.Series) -> pd.Series:
    return (
        nome.astype("string").str.normalize("NFKD").str.encode("ascii", "ignore")
        .str.decode("ascii").str.lower().str.replace(r"[^a-z ]", "", regex=True).str.strip()
    )


UF_IBGE = {11: "RO", 12: "AC", 13: "AM", 14: "RR", 15: "PA", 16: "AP", 17: "TO", 21: "MA",
           22: "PI", 23: "CE", 24: "RN", 25: "PB", 26: "PE", 27: "AL", 28: "SE", 29: "BA",
           31: "MG", 32: "ES", 33: "RJ", 35: "SP", 41: "PR", 42: "SC", 43: "RS", 50: "MS",
           51: "MT", 52: "GO", 53: "DF"}


def _centroides() -> pd.DataFrame:
    """Coordenadas das sedes municipais (IBGE, via kelvins/municipios-brasileiros)."""
    c = pd.read_csv(url("municipios"))
    c["uf"] = c["codigo_uf"].map(UF_IBGE)
    c["mun_norm"] = _normalizar(c["nome"])
    c = c.rename(columns={"latitude": "lat_mun", "longitude": "lon_mun"})
    return c.drop_duplicates(["uf", "mun_norm"])[["uf", "mun_norm", "lat_mun", "lon_mun"]]


def _dist_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _utm_para_lonlat(n: pd.Series, e: pd.Series, lat_ref: pd.Series, lon_ref: pd.Series):
    """UTM SAD69 (fusos 21–23 S) -> lon/lat. Corrige N/E trocados e escolhe o fuso cujo
    resultado fica mais perto do centroide do município."""
    from pyproj import Transformer

    n = pd.to_numeric(n, errors="coerce").to_numpy(float)
    e = pd.to_numeric(e, errors="coerce").to_numpy(float)
    trocado = (e > 1e6) & (n < 1e6)
    n, e = np.where(trocado, e, n), np.where(trocado, n, e)
    valido = (n > 6e6) & (n < 1e7) & (e > 1e5) & (e < 9e5)

    melhores = np.full((len(n), 3), np.nan)  # lon, lat, dist
    for epsg in (29191, 29192, 29193):
        lon, lat = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform(e, n)
        d = _dist_km(lat, lon, lat_ref.to_numpy(float), lon_ref.to_numpy(float))
        melhor = valido & np.isfinite(d) & ~(d >= melhores[:, 2])
        melhores[melhor] = np.column_stack([lon, lat, d])[melhor]
    return melhores[:, 0], melhores[:, 1]


def _coords_soildata() -> pd.DataFrame:
    """Coordenadas do SoilData para perfis do BDSolos (sisb_id = Código PA)."""
    from pedoclima.soil import soildata

    s = soildata.ler(usecols=["sisb_id", "coord_x", "coord_y", "coord_fonte"])
    s["perfil"] = pd.to_numeric(s["sisb_id"], errors="coerce")
    s = s.dropna(subset=["perfil", "coord_x", "coord_y"]).drop_duplicates("perfil")
    return s.rename(columns={"coord_x": "lon_sd", "coord_y": "lat_sd", "coord_fonte": "fonte_sd"})[
        ["perfil", "lon_sd", "lat_sd", "fonte_sd"]
    ]


def ler(
    ufs: list[str] | None = None,
    apenas_georreferenciados: bool = True,
    completar_com_soildata: bool = True,
) -> pd.DataFrame:
    """Lê o BDSolos em formato longo (um horizonte por linha) com nomes curtos.

    Perfis sem coordenada no BDSolos recebem a do SoilData quando `completar_com_soildata`
    (pareamento por sisb_id = Código PA; `coord_origem` = 'soildata:<fonte>').

    Colunas de georreferenciamento: `lon`, `lat`, `coord_origem` ('dms', 'utm', ...) e
    `dist_mun_km` (distância ao centroide do município declarado; útil para controle de
    qualidade).
    """
    bruto = pd.read_csv(url("bdsolos"), sep=";", dtype=str, low_memory=False)
    bruto = bruto[bruto["UF"].isin(UFS_VALIDAS)]

    df = bruto[list(COLUNAS)].rename(columns=COLUNAS)
    for c in NUMERICAS:
        df[c], ld = _numero(df[c])
        if ld.any():
            df[f"{c}_ld"] = ld

    # Graus/min/seg. O Brasil está todo a oeste de Greenwich; latitude norte só é aceita
    # nas UFs que têm território no hemisfério norte.
    lat = _dms(bruto["Latitude Graus"], bruto["Latitude Minutos"], bruto["Latitude Segundos"])
    lon = _dms(bruto["Longitude Graus"], bruto["Longitude Minutos"], bruto["Longitude Segundos"])
    norte = bruto["Latitude Hemisfério"].eq("Norte") & bruto["UF"].isin(["RR", "AP", "AM", "PA"])
    df["lat"] = np.where(norte, lat, -lat)
    df["lon"] = -lon
    df["coord_origem"] = np.where(df["lat"].notna(), "dms", None)

    # Centroide do município para escolher o fuso UTM e medir a distância
    df["mun_norm"] = _normalizar(df["municipio"])
    df = df.merge(_centroides(), on=["uf", "mun_norm"], how="left")
    df.index = bruto.index

    sem_dms = df["lat"].isna() & bruto["Northing"].notna()
    if sem_dms.any():
        lon_u, lat_u = _utm_para_lonlat(
            bruto.loc[sem_dms, "Northing"], bruto.loc[sem_dms, "Easting"],
            df.loc[sem_dms, "lat_mun"], df.loc[sem_dms, "lon_mun"],
        )
        df.loc[sem_dms, "lon"] = lon_u
        df.loc[sem_dms, "lat"] = lat_u
        df.loc[sem_dms & df["lat"].notna(), "coord_origem"] = "utm"

    if completar_com_soildata:
        df["_pa"] = pd.to_numeric(df["perfil"], errors="coerce")
        sd = _coords_soildata().rename(columns={"perfil": "_pa"})
        df = df.reset_index(drop=True).merge(sd, on="_pa", how="left")
        falta = df["lat"].isna() & df["lat_sd"].notna()
        df.loc[falta, "lat"] = df.loc[falta, "lat_sd"]
        df.loc[falta, "lon"] = df.loc[falta, "lon_sd"]
        df.loc[falta, "coord_origem"] = "soildata:" + df.loc[falta, "fonte_sd"].fillna("?")
        df = df.drop(columns=["_pa", "lat_sd", "lon_sd", "fonte_sd"])

    df["dist_mun_km"] = _dist_km(df["lat"], df["lon"], df["lat_mun"], df["lon_mun"])
    ano = pd.to_numeric(df["data_coleta"].str.extract(r"(\d{4})\s*$")[0], errors="coerce")
    df["ano_coleta"] = ano.where(ano.between(1940, 2026))
    df["id_ponto"] = "bds|" + df["trabalho"].astype(str) + "|" + df["perfil"].astype(str)
    df = df.drop(columns=["mun_norm"])

    if ufs:
        df = df[df["uf"].isin(ufs)]
    if apenas_georreferenciados:
        df = df[df["lat"].notna() & df["lon"].notna()]
    return df.reset_index(drop=True)
