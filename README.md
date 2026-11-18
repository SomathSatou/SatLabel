# SatLabel — Pipeline d'étiquetage d'images satellite

Projet de recherche : construire un dataset de zones étiquetées (occupation du sol CORINE Land Cover + éléments linéaires OpenStreetMap) à partir d'imagerie Sentinel-2 sur la France métropolitaine, pour la génération de cartes et la recherche en étiquetage automatique.

## 1. Contenu du projet

| Dossier | Contenu |
|---|---|
| `biblio/` | `satlabel.bib` — bibliographie BibTeX évolutive |
| `notes/` | Notes par article (`articles/`) + synthèse de l'état de l'art |
| `benchmark/` | `resultats.csv`, configs Lightning, notebooks Colab/Kaggle |
| `code/` | Package Python `satlabel` (acquisition, labels, tiling, modèles, eval) |
| `notebooks/` | Exploration et visualisation QC |
| `data/` | Données volumineuses — **hors git** |

## 2. Feuille de route

Voir `megaplan.md` pour le plan détaillé. Phases :

1. État de l'art + bibliographie (premier livrable)
2. Benchmark multi-familles sur BigEarthNet v2.0
3. Pipeline dataset France : S2 L2A + CLC 2018 + OSM → tuiles 256 px
4. QC human-in-the-loop + dataset v1

## 3. Contraintes

- GPU : RTX 4060 **Ti 16 Go** en local ; Colab T4 / Kaggle P100 pour les gros runs
- Stack : PyTorch + Lightning + timm ; rasterio/geopandas ; benchmark via `geobench_v2` (sous WSL2 Ubuntu — voir §5)
- Conventions ObsidianPro : notes en français, numérotation `X.Y`, citations académiques

## 4. Skill associé

Le skill global `/sat-research` recharge le contexte du projet (méga-plan, décisions, conventions) et fournit des workflows : ajout d'article (note + .bib), log de benchmark, journal d'expériences.

## 5. Environnement Python (Phase 2)

Setup retenu : **WSL2 Ubuntu 24.04 + venv** (`uv`), le code et les données restent dans le vault via `/mnt/f` (décision consignée dans `megaplan.md` §1).

```bash
# Dans WSL2 Ubuntu — une seule fois
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv venv ~/venvs/satlabel --python 3.12 --seed
cd /mnt/f/Pro/ObsidianPro/Recherche/SatLabel/code
uv pip install --python ~/venvs/satlabel/bin/python -e .[benchmark]
# ou reproductible : uv pip install -r requirements-lock.txt puis -e . --no-deps
```

Commandes benchmark (depuis `/mnt/f/Pro/ObsidianPro/Recherche/SatLabel`) :

```bash
PY=~/venvs/satlabel/bin/python
$PY code/scripts/download_benv2.py                                   # sous-ensemble GeoBench-2 (~9,1 Go)
$PY code/scripts/qc_benv2.py                                         # QC : splits, classes, PNG
$PY code/scripts/train_classical.py --config benchmark/configs/rf_benv2.yaml    # ou xgb_benv2.yaml
$PY code/scripts/train_resnet.py --config benchmark/configs/resnet50_rgb.yaml [--fast-dev-run]
$PY code/scripts/eval_remoteclip.py --config benchmark/configs/remoteclip_zeroshot.yaml
```

Configs disponibles : `rf_benv2`, `xgb_benv2` (classiques), `resnet50_rgb`, `efficientnet_b0_rgb`, `vit_s16_rgb` (classification), `remoteclip_zeroshot` (foundation, eval seule). Vue consolidée : `benchmark/dashboard.html`.

Résultats consolidés dans `benchmark/resultats.csv` ; logs TensorBoard dans `benchmark/logs/` (hors git). Fallback sans WSL2 : Miniconda + env conda-forge (GDAL).
