"""Base química do BDSolos na região Sul, camada 0–20 cm (coordenadas completadas pelo SoilData)."""

from pedoclima.config import caminho, carregar_config
from pedoclima.soil import bdsolos, media_ponderada_camada

cfg = carregar_config()
VARS = ["ph_h2o", "ph_kcl", "ca", "mg", "k", "sb", "h", "al", "ctc", "v_pct", "m_pct", "p",
        "carbono", "argila", "silte", "areia"]
META = ["id_ponto", "trabalho", "titulo", "perfil", "uf", "municipio", "lon", "lat",
        "coord_origem", "dist_mun_km", "ano_coleta", "uso_atual", "material_origem",
        "litologia", "sibcs", "ordem", "subordem"]

df = bdsolos.ler(ufs=cfg["area_estudo"]["ufs"])
camada = media_ponderada_camada(df, VARS, cfg["camada"]["topo_cm"], cfg["camada"]["base_cm"])
base = df.drop_duplicates("id_ponto")[META].merge(camada, on="id_ponto")

saida = caminho("interim") / "bdsolos_sul_0_20cm.parquet"
base.to_parquet(saida, index=False)

print(f"Perfis georreferenciados: {len(base)}")
print("Origem da coordenada:", base["coord_origem"].value_counts().to_dict())
print(base[VARS[:12]].notna().groupby(base["uf"]).sum().assign(total=base.groupby("uf").size()))
print("pH + Al + V%:", base[["ph_h2o", "al", "v_pct"]].notna().all(axis=1).sum())
print("Coordenada a >100 km do município:", (base["dist_mun_km"] > 100).sum())
print(f"Salvo em {saida}")
