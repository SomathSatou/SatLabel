# Foundation Models for Remote Sensing and Earth Observation: A Survey (Xiao et al., 2024)

**Venue** : IEEE Geoscience and Remote Sensing Magazine (accepté) ; arXiv | **Lien** : https://arxiv.org/abs/2410.16602 | **Clé bib** : `xiao2024-foundation`

## 1. Résumé

La survey de référence la plus complète sur les foundation models en observation de la Terre : catégorise les RSFMs en modèles visuels, vision-langage, LLM et au-delà, avec benchmark sur datasets publics.

## 2. Méthode / contribution

- Taxonomie : VFMs (self-supervised), VLMs (CLIP-like), LLMs géospatiaux, modèles génératifs
- Recensement systématique des datasets de pré-entraînement (modalité, volume, résolution — Sentinel-1/2, NAIP, MODIS, GEE)
- Benchmark comparatif des RSFMs sur des tâches aval standard (classification, segmentation, détection)
- Repo associé : `github.com/xiaoaoran/awesome-RSFMs` (maintenu)

## 3. Données utilisées

Méta-analyse des datasets utilisés par chaque FM (fMoW, BigEarthNet, SEN12MS, MillionAID, SSL4EO…).

## 4. Métriques et résultats

Tableaux comparatifs par modèle et par tâche ; constat : les RSFMs dominent en low-label regime mais l'écart se réduit en full-fine-tuning supervisé sur gros datasets.

## 5. Limites

- Domaine mouvant : modèles post-2024 (TerraMind, Clay v1.5…) partiellement couverts
- Benchmarks hétérogènes entre papiers (protocoles non unifiés)

## 6. Pertinence pour SatLabel

Carte du territoire pour choisir les FM à benchmarker (famille 4) : prioriser ceux pré-entraînés sur Sentinel-2 multi-spectral (SatMAE, Prithvi, TerraMind) plutôt que RGB-only. Le repo awesome-RSFMs alimente la bibliographie évolutive.
