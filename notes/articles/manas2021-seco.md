# Seasonal Contrast: Unsupervised Pre-Training From Uncurated Remote Sensing Data (Mañas et al., 2021)

**Venue** : ICCV | **Lien** : arXiv:2103.16607 | **Clé bib** : `manas2021-seco`

## 1. Résumé

SeCo : adaptation de SimCLR à la télédétection — les **images d'un même lieu à différentes saisons sont des augmentations naturelles** l'une de l'autre. Premier signal fort que le pré-entraînement EO-natif bat le CV générique.

## 2. Méthode / contribution

- Contrastive learning où les positives = dates différentes d'une même tuile (le land cover est stable, l'apparence varie)
- Pré-entraînement sur ~1 M de tuiles S2 non labellisées (SeCo dataset)
- Transfert : linear probe et fine-tuning sur classification d'occupation du sol

## 3. Données utilisées

Sentinel-2 RGB (200 000 emplacements × ~5 dates) ; éval sur EuroSAT, BigEarthNet, et tâches aval.

## 4. Métriques et résultats

Surpasse MoCo/ImageNet-pretrained sur land cover, surtout en low-label regime ; démontre que la dimension temporelle S2 est un signal d'apprentissage exploitable gratuitement.

## 5. Limites

- RGB seulement ; résolution d'entrée 224 px ImageNet-style
- Pas de masques pixel-level — représentations optimisées pour la classification

## 6. Pertinence pour SatLabel

Justifie l'extension « série temporelle v2 » : la variabilité saisonnière est une supervision gratuite. Ses poids pré-entraînés S2 (publics) sont un backbone candidat pour le linear probing dans le benchmark — famille la plus légère en compute.
