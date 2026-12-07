"""Inventário dos dados de solo do SoilData na região Sul (camada 0–20 cm)."""


from pedoclima.config import caminho, carregar_config
from pedoclima.soil import media_ponderada_camada
from pedoclima.soil.soildata import ler

cfg = carregar_config()
VARS = ["ph", "ctc", "carbono", "argila", "areia", "silte"]

df = ler(ufs=cfg["area_estudo"]["ufs"])
camada = media_ponderada_camada(
    df, VARS, cfg["camada"]["topo_cm"], cfg["camada"]["base_cm"],
    topo_col="profund_sup", base_col="profund_inf",
)
meta = df.drop_duplicates("id_ponto")[
    ["id_ponto", "dataset_id", "estado_id", "coord_x", "coord_y", "data_ano", "taxon_sibcs"]
]
camada = meta.merge(camada, on="id_ponto")

saida = caminho("interim") / "soildata_sul_0_20cm.parquet"
camada.to_parquet(saida, index=False)

print(f"Perfis georreferenciados: {len(camada)}")
print(camada[VARS].notna().groupby(camada["estado_id"]).sum())
print(f"pH e CTC juntos: {(camada.ph.notna() & camada.ctc.notna()).sum()}")
print(f"Salvo em {saida}")
