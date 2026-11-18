# Vision Foundation Models in Remote Sensing: A Survey (Lu et al., 2024)

**Venue** : arXiv | **Lien** : https://arxiv.org/abs/2408.03464 | **Clé bib** : `lu2024-vision`

## 1. Résumé

Survey focalisée sur les vision foundation models en télédétection entre juin 2021 et juin 2024 — la période charnière où le domaine bascule vers les ViT et l'auto-supervisé.

## 2. Méthode / contribution

- Classification des modèles par architecture, dataset de pré-entraînement et paradigme (contrastif, MAE, distillation)
- Analyse empirique : le pré-entraînement MAE (SatMAE, Scale-MAE) apporte jusqu'à +14 % en classification d'occupation du sol et +1,7 % mIoU en segmentation multi-résolution
- Discussion des besoins en compute et des stratégies de réduction (adaptateurs, LoRA, linear probing)

## 3. Données utilisées

Comparaison des benchmarks publiés par les modèles eux-mêmes (EuroSAT, BigEarthNet, RESISC-45, fMoW, datasets de segmentation).

## 4. Métriques et résultats

Synthèse des résultats rapportés : gains du SSL contrastif (SeCo) et MAE sur les tâches de classification ; résultats de segmentation plus mitigés selon la résolution d'entrée.

## 5. Limites

- Fenêtre temporelle 2021-2024 : ne couvre pas TerraMind, Clay v1.5, les modèles any-to-any
- Peu de détails sur les coûts d'inférence/fine-tuning réels (pas de VRAM mesuré)

## 6. Pertinence pour SatLabel

Justifie le choix de la famille « foundation models » dans le benchmark et donne des attentes chiffrées. Confirme que sur 8 Go VRAM, linear probing + fine-tuning partiel (adaptateurs) est la voie réaliste vs full fine-tuning.
