# pedoclima

Controles climáticos e texturais da fertilidade dos solos da região Sul do Brasil: uma abordagem com aprendizado de máquina. Veja a [proposta](proposta.md).

## Estrutura

```
config/config.yaml        configuração central (área, camada, clima, CAD, GEE, URLs das fontes)
scripts/                  etapas numeradas do processamento
src/pedoclima/
  fontes.py               URLs dos dados (releases do GitHub e URLs raw)
  soil/                   leitores do BDSolos e do SoilData; harmonização para 0–20 cm;
                          classes de material de origem, uso e vegetação (covariaveis.py)
  climate/                CAD = DTA × z e balanço hídrico (via agrometeorologiapy)
  gee/                    normais do BR-DWGD, AWC e amostragem em pontos no Earth Engine
  mapeamento/             geologia IBGE em classes, predição quantílica (etapa 2)
  analise/                efeito parcial, modelo misto, partição da variância, XGBoost + SHAP (etapa 1)
  figuras.py              estilo e mapas base das figuras
figuras/                  figuras, mapas e análises exploratórias (versionadas)
data/interim/             produtos intermediários gerados pelos scripts (fora do git)
tests/                    testes (pytest)
```

## Dados

Os dados brutos **não ficam na máquina nem no git**: estão no release
[`dados-brutos-v1`](https://github.com/fcoliveira-utfpr/pedoclima/releases/tag/dados-brutos-v1)
e o código os lê direto pela URL (ver `fontes` em `config/config.yaml`). Os dados de clima e
de AWC são processados no Google Earth Engine (projeto `mapbiomas-brazil`; assets gerados vão
para `projects/fcoliveira/assets/pedoclima`).

| Dado | Fonte | Uso no projeto |
|---|---|---|
| Perfis de solo com química completa (pH, Ca, Mg, K, Al, H, S, T, V, m, P, C) | BDSolos/Embrapa, Redape | Base química principal |
| Perfis de solo harmonizados (pH, CTC, C, granulometria) e coordenadas | SoilData/MapBiomas | Coordenadas dos perfis do BDSolos (`sisb_id` = Código PA) |
| Precipitação, Tmax, Tmin e ETo diárias, grade de 0,1° | BR-DWGD (Xavier et al., 2022) no GEE; séries dos pontos no release [`dados-gee-v1`](https://github.com/fcoliveira-utfpr/pedoclima/releases/tag/dados-gee-v1) | Normais, balanço hídrico diário, SPI, SPEI, veranicos |
| Água disponível (AWC, m³/m³, 0–120 cm) por polígono do mapa de solos 1:250.000 | ANA/UFPR (2021), asset `projects/fcoliveira/assets/AWC_br` | DTA (mm/cm) = AWC × 10; CAD = DTA × z |
| ONI e MEI.v2 mensais | NOAA CPC e NOAA PSL (lidos pela URL) | Teleconexão ENSO e ENSO no ano da coleta |
| Relevo (Copernicus DEM GLO-30, versão 2024_1) | ESA/Copernicus no GEE | Altitude, declividade e TPI a 1 km |
| Argila e areia 0–20 cm (coleção 4) e uso e cobertura (coleção 11) | MapBiomas Solo e MapBiomas no GEE | Covariáveis do mapeamento (uso de 1985) |
| Geologia 1:250.000 (versão 2026) | IBGE/BDIA (geoftp) | Classes de material de origem em todo o Sul |
| Sedes municipais (IBGE) | kelvins/municipios-brasileiros | Escolha do fuso UTM e controle de qualidade das coordenadas |
| Limites das UFs | API de malhas do IBGE | Mapas |

## Execução

É necessário ter o [uv](https://docs.astral.sh/uv/) instalado.

```bash
uv sync --extra gee --extra ml --extra spatial
uv run python scripts/01_inventario_soildata.py      # inventário SoilData, 0–20 cm
uv run python scripts/02_base_bdsolos.py             # base química BDSolos, 0–20 cm
uv run python scripts/03_clima_awc_balanco.py        # clima (Xavier), AWC e balanço hídrico (GEE)
uv run python scripts/04_figuras_exploratorias.py    # figuras em figuras/
uv run python scripts/05_series_diarias_gee.py       # séries diárias (GEE) -> release dados-gee-v1
uv run python scripts/06_indices_climaticos.py       # balanço diário, SPI, SPEI, veranicos, ENSO
uv run python scripts/07_figuras_indices.py          # figuras dos índices
uv run python scripts/08_efeito_parcial_clima.py     # etapa 1: efeito parcial do clima (H1)
uv run python scripts/09_figuras_efeito_parcial.py   # figuras da etapa 1
uv run python scripts/10_ml_shap.py                  # XGBoost + SHAP, validação espacial
uv run python scripts/11_figuras_ml.py               # figuras do XGBoost/SHAP
uv run python scripts/12_covariaveis_mapa.py         # etapa 2: covariáveis 1 km -> release covariaveis-v1
uv run python scripts/13_mapas_quimica.py            # etapa 2: mapas com incerteza -> release mapas-v1
uv run pytest
```

## Como citar as fontes

- **BDSolos:** EMBRAPA. *Dados morfológicos e analíticos de solos do Brasil.* Redape, 2026. Versão 2. DOI: [10.48432/DDBVFO](https://doi.org/10.48432/DDBVFO). Licença CC BY-NC 4.0.
- **SoilData:** MAPBIOMAS; SOILDATA. *Brazilian Soil Dataset 2024.* Repositório SoilData, 2025. Versão 3. DOI: [10.60502/SoilData/BCAV2B](https://doi.org/10.60502/SoilData/BCAV2B).
- **BR-DWGD:** XAVIER, A. C.; SCANLON, B. R.; KING, C. W.; ALVES, A. I. New improved Brazilian daily weather gridded data (1961–2020). *International Journal of Climatology*, v. 42, n. 16, p. 8390–8404, 2022. DOI: [10.1002/joc.7731](https://doi.org/10.1002/joc.7731).
- **Catálogo comunitário do GEE (BR-DWGD):** ROY, S.; MAJUMDAR, S.; SWETNAM, T. L. A community data commons for equitable Earth science. *Earth's Future*, v. 14, e2026EF009796, 2026. DOI: [10.1029/2026EF009796](https://doi.org/10.1029/2026EF009796).
- **Balanço hídrico:** THORNTHWAITE, C. W.; MATHER, J. R. *The water balance.* Centerton: Drexel Institute of Technology, 1955. (Publications in Climatology, v. 8, n. 1).
- **agrometeorologiapy:** DE OLIVEIRA, F. C. *agrometeorologiapy: agrometeorology formulas in Python.* Versão 1.4.0, 2026. Disponível em: <https://github.com/fcoliveira-utfpr/agrometeorologiapy>.
- **AWC (água disponível):** AGÊNCIA NACIONAL DE ÁGUAS E SANEAMENTO BÁSICO (ANA); UNIVERSIDADE FEDERAL DO PARANÁ (UFPR). *Capacidade de água disponível – CAD ou AWC dos solos no Brasil.* 1. ed. Brasília: ANA, 2021. Escala 1:250.000. Disponível em: <https://metadados.snirh.gov.br/geonetwork/srv/api/records/28fe4baa-66f3-4f6b-b0d2-890abf5910c4>. AWC = θcc − θpmp (m³/m³), por funções de pedotransferência (Saxton et al., 1986; Saxton & Rawls, 2006) sobre o mapa de solos RADAM/IBGE, representativa de 0–120 cm. Produto do Atlas Irrigação (ANA, 2021).
- **ONI:** NOAA CLIMATE PREDICTION CENTER. *Oceanic Niño Index (ONI).* Disponível em: <https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt>.
- **MEI.v2:** WOLTER, K.; TIMLIN, M. S. El Niño/Southern Oscillation behaviour since 1871 as diagnosed in an extended multivariate ENSO index (MEI.ext). *International Journal of Climatology*, v. 31, n. 7, p. 1074–1087, 2011. DOI: [10.1002/joc.2336](https://doi.org/10.1002/joc.2336). Dados: <https://psl.noaa.gov/enso/mei/>.
- **SPI:** MCKEE, T. B.; DOESKEN, N. J.; KLEIST, J. The relationship of drought frequency and duration to time scales. In: CONFERENCE ON APPLIED CLIMATOLOGY, 8., 1993, Anaheim. *Proceedings...* Boston: AMS, 1993. p. 179–184.
- **SPEI:** VICENTE-SERRANO, S. M.; BEGUERÍA, S.; LÓPEZ-MORENO, J. I. A multiscalar drought index sensitive to global warming: the Standardized Precipitation Evapotranspiration Index. *Journal of Climate*, v. 23, n. 7, p. 1696–1718, 2010. DOI: [10.1175/2009JCLI2909.1](https://doi.org/10.1175/2009JCLI2909.1).
- **Copernicus DEM:** EUROPEAN SPACE AGENCY; AIRBUS. *Copernicus DEM GLO-30* (versão 2024_1). DOI: [10.5270/ESA-c5d3d65](https://doi.org/10.5270/ESA-c5d3d65).
- **MapBiomas uso e cobertura:** SOUZA, C. M. et al. Reconstructing three decades of land use and land cover changes in Brazilian biomes with Landsat archive and Earth Engine. *Remote Sensing*, v. 12, n. 17, 2735, 2020. DOI: [10.3390/rs12172735](https://doi.org/10.3390/rs12172735). Coleção 11.
- **MapBiomas Solo:** PROJETO MAPBIOMAS. *Mapeamento da granulometria dos solos do Brasil* — coleção 4. Disponível em: <https://brasil.mapbiomas.org>.
- **Geologia:** INSTITUTO BRASILEIRO DE GEOGRAFIA E ESTATÍSTICA (IBGE). *Mapeamento de recursos naturais do Brasil: geologia, escala 1:250.000.* Versão 2026. Rio de Janeiro: IBGE, 2026. Disponível em: <https://geoftp.ibge.gov.br/informacoes_ambientais/geologia/>.
- **Partição da variância:** BORCARD, D.; LEGENDRE, P.; DRAPEAU, P. Partialling out the spatial component of ecological variation. *Ecology*, v. 73, n. 3, p. 1045–1055, 1992. DOI: [10.2307/1940179](https://doi.org/10.2307/1940179).
- **TreeSHAP:** LUNDBERG, S. M. et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, v. 2, p. 56–67, 2020. DOI: [10.1038/s42256-019-0138-9](https://doi.org/10.1038/s42256-019-0138-9).
- **XGBoost:** CHEN, T.; GUESTRIN, C. XGBoost: a scalable tree boosting system. In: KDD '16, 2016. p. 785–794. DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785).
- **Sedes municipais:** PRADO, K. S. *municipios-brasileiros* (dados do IBGE). Disponível em: <https://github.com/kelvins/municipios-brasileiros>.
