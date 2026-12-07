"""Extração de covariáveis no Google Earth Engine (requer o extra `gee`)."""


def inicializar(projeto: str | None = None) -> None:
    """Autentica (se necessário) e inicializa o Earth Engine."""
    import ee

    from pedoclima.config import carregar_config

    projeto = projeto or carregar_config()["gee"]["projeto"]
    try:
        ee.Initialize(project=projeto)
    except ee.EEException:
        ee.Authenticate()
        ee.Initialize(project=projeto)
