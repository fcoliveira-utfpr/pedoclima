"""Base química do BDSolos na região Sul, camada 0–20 cm (coordenadas completadas pelo SoilData).

Inclui as covariáveis de controle do perfil: classes de material de origem, uso atual e
vegetação primária, e os índices de intemperismo do ataque sulfúrico (Ki, Kr, Fe2O3) como
média ponderada de 0–100 cm.
"""

from pedoclima.config import caminho, carregar_config
from pedoclima.soil import bdsolos, covariaveis, media_ponderada_camada

cfg = carregar_config()
VARS = ["ph_h2o", "ph_kcl", "ca", "mg", "k", "sb", "h", "al", "ctc", "v_pct", "m_pct", "p",
        "carbono", "argila", "silte", "areia"]
INTEMPERISMO = ["ki", "kr", "fe2o3"]
META = ["id_ponto", "trabalho", "titulo", "perfil", "uf", "municipio", "lon", "lat",
        "coord_origem", "dist_mun_km", "ano_coleta", "altitude", "uso_atual", "material_origem",
        "litologia", "grupo_geol", "formacao_geol", "vegetacao_primaria", "relevo",
        "atividade_argila", "sibcs", "ordem", "subordem", "drenagem"]

df = bdsolos.ler(ufs=cfg["area_estudo"]["ufs"])
camada = media_ponderada_camada(df, VARS, cfg["camada"]["topo_cm"], cfg["camada"]["base_cm"])
perfil = media_ponderada_camada(df, INTEMPERISMO, 0, 100, cobertura_minima=0.3)
perfil = perfil.rename(columns={c: f"{c}_0_100" for c in perfil.columns if c != "id_ponto"})

base = (df.drop_duplicates("id_ponto")[META]
        .merge(camada, on="id_ponto").merge(perfil, on="id_ponto", how="left"))
base["material_classe"] = covariaveis.material_de_origem(base)
base["uso_classe"] = covariaveis.uso(base["uso_atual"])
base["vegetacao_classe"] = covariaveis.vegetacao(base["vegetacao_primaria"])

saida = caminho("interim") / "bdsolos_sul_0_20cm.parquet"
base.to_parquet(saida, index=False)

print(f"Perfis georreferenciados: {len(base)}")
print("Origem da coordenada:", base["coord_origem"].value_counts().to_dict())
print(base[VARS[:12]].notna().groupby(base["uf"]).sum().assign(total=base.groupby("uf").size()))
print("pH + Al + V%:", base[["ph_h2o", "al", "v_pct"]].notna().all(axis=1).sum())
print("Coordenada a >100 km do município:", (base["dist_mun_km"] > 100).sum())
for c in ["material_classe", "uso_classe", "vegetacao_classe"]:
    print(base[c].value_counts().to_dict())
print("Ki, Kr, Fe2O3 (0–100 cm):", base[[f"{c}_0_100" for c in INTEMPERISMO]].notna().sum().to_dict())
print(f"Salvo em {saida}")
