# reBEN: Refined BigEarthNet Dataset for Remote Sensing Image Analysis (Clasen et al., 2025)

**Venue** : IGARSS 2025 ; arXiv | **Lien** : https://arxiv.org/abs/2407.03653 | **Clé bib** : `clasen2025-reben`

## 1. Résumé

Refonte complète de BigEarthNet (« BigEarthNet v2.0 ») : 549 488 paires de patchs Sentinel-1 + Sentinel-2, avec cartes de référence **pixel-level** et labels multi-labels CLC 2018 actualisés, plus un split géographique anti-fuite.

## 2. Méthode / contribution

- Patchs 1 200 × 1 200 m issus des mêmes tuiles que BigEarthNet, re-corrigés avec la dernière version de sen2cor (meilleure correction atmosphérique)
- Double annotation : multi-labels scène (19 classes CLC) **et** carte de référence dense par pixel → rend possible la segmentation sémantique
- Algorithme de split géographique réduisant la corrélation spatiale train/val/test
- Outils de conversion vers format optimisé DL (parquet/WebDataset-like) + poids pré-entraînés

## 3. Données utilisées

Sentinel-2 L2A (12 bandes, resamplées 10 m) + Sentinel-1 GRD (VV, VH) ; CLC 2018 version la plus récente pour les labels.

## 4. Métriques et résultats

Baselines multi-label et multi-modal fournies ; la combinaison S1+S2 améliore les classes difficiles (zones humides, cultures). Métriques mAP/F1/F2.

## 5. Limites

- Résolution native CLC : les cartes pixel-level restent dérivées d'un produit à MMU 25 ha → bords de polygones lisses, pas de routes fines
- Volume (~59 Gio S2 seul) → sous-échantillonnage nécessaire

## 6. Pertinence pour SatLabel

Version à utiliser en phase 2 : c'est le seul support CLC offrant à la fois multi-labels scène (famille classification) et cartes pixel-level (famille segmentation) — permet de benchmarker les deux familles sur les mêmes données. Le split géographique est le modèle à suivre pour notre propre dataset.
