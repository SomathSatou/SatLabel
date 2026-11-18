# A Genealogy of Foundation Models in Remote Sensing (Lane & Karimzadeh, 2025)

**Venue** : ACM SIGSPATIAL (accepté) ; arXiv | **Lien** : https://arxiv.org/abs/2504.17177 | **Clé bib** : `lane2025-genealogy`

## 1. Résumé

Analyse généalogique des foundation models en télédétection : retrace pour chaque modèle ses racines en computer vision (SimCLR, MoCo, MAE, CLIP…) et évalue ce que l'adaptation au domaine EO apporte (ou non).

## 2. Méthode / contribution

- Généalogie modèle par modèle : SeCo (SimCLR + augmentations temporelles), SatMAE (MAE + spectral), CROMA (MAE + contrastif multi-modal S1/S2)…
- Distinction single-sensor vs multi-sensor — le cœur de la spécificité EO
- Discussion de l'exploitation des données non labellisées saisonnières et multi-capteurs

## 3. Données utilisées

Analyse des datasets de pré-entraînement de chaque modèle (SSL4EO-S12, fMoW, BigEarthNet…).

## 4. Métriques et résultats

Constat qualitatif étayé : les modèles natifs EO (ex. SeCo vs MoCo générique) surpassent les modèles CV directement transplantés — le domain gap satellite↔naturel est réel.

## 5. Limites

- Survey analytique sans benchmark expérimental propre
- Orientée représentation learning, peu sur la segmentation dense fine

## 6. Pertinence pour SatLabel

Cadre théorique pour l'hypothèse de notre benchmark : « un FM natif EO bat un backbone ImageNet à qualité de label égale ». Éclaire aussi l'extension v2 (série temporelle, fusion Sentinel-1 SAR).
