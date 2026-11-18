# Benchmarking and scaling of deep learning models for land cover image classification (Papoutsis et al., 2022/2023)

**Venue** : ISPRS Journal of Photogrammetry and Remote Sensing | **Lien** : https://doi.org/10.1016/j.isprsjprs.2022.11.012 | **Clé bib** : `papoutsis2022-benchmarking`

## 1. Résumé

**L'article modèle pour notre benchmark** : premier zoo de 62 modèles DL évalués sur BigEarthNet avec métriques, hardware et protocole communs — exactement la méthodologie qu'on veut reproduire à notre échelle.

## 2. Méthode / contribution

- Comparaison CNN (ResNet, EfficientNet, WRN), MLP, ViT sur le multi-label 19 classes de BigEarthNet
- Métriques communes : F-score moyen, temps d'entraînement, taux d'inférence — mêmes GPU
- Compound scaling à la EfficientNet appliqué à un WRN léger + Efficient Channel Attention → SOTA avec 10× moins de paramètres
- Tous les modèles entraînés publiés comme encodeurs réutilisables (transfer learning)

## 3. Données utilisées

BigEarthNet-S2 v1 (multi-label, 19 classes CLC).

## 4. Métriques et résultats

Le WRN-EfficientNet-ECA atteint +4,5 % F-score vs ResNet-50 baseline ; EfficientNets dominent le ratio qualité/coût. Publication du code distribué multi-GPU.

## 5. Limites

- Scène multi-label uniquement — pas de segmentation pixel-level
- Basé sur BigEarthNet v1 (labels bruités, split adjacent) — les valeurs absolues sont un peu optimistes vs reBEN
- Pas de foundation models (pré-2022)

## 6. Pertinence pour SatLabel

Protocole à reproduire : métriques (mAP, F1/F2 micro-macro, tps train, img/s, params), tableau comparatif, publier les poids. Leurs encodeurs pré-entraînés sont des backbones candidats directs pour nos expériences. Le constat « efficacité > taille » rassure pour la contrainte 4060.
