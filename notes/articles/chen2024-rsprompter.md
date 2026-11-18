# RSPrompter: Learning to Prompt for Remote Sensing Instance Segmentation Based on Visual Foundation Model (Chen et al., 2024)

**Venue** : IEEE TGRS | **Lien** : arXiv:2306.16269 | **Clé bib** : `chen2024-rsprompter`

## 1. Résumé

Représentant de la famille « adapter SAM à la télédétection » : apprend des prompts automatiques au lieu des clics manuels pour produire de la segmentation d'instances sur imagerie RS.

## 2. Méthode / contribution

- Prompt learner qui génère les embeddings de prompts pour SAM (figé) selon l'image RS
- Variantes anchor-based et query-based
- Montre que SAM brut transfère mal au domaine satellite mais devient compétitif avec prompting appris

## 3. Données utilisées

WHU building, NWPU VHR-10, datasets ISPRS — imagerie haute résolution principalement.

## 4. Métriques et résultats

Segmentation d'instances compétitive avec peu d'annotations vs entraînement complet.

## 5. Limites

- Conçu pour la segmentation d'instances (bâtiments, objets) haute rés — pas la segmentation sémantique de zones LULC à 10 m
- Le domain gap est plus marqué à 10 m multispectral qu'en VHR RGB
- Écosystème SAM-RS fragmenté (SAMRS, GeoSAM, Earth-SAM…) sans standard

## 6. Pertinence pour SatLabel

Pas un candidat principal du benchmark (mauvaise adéquation tâche/échelle) mais à citer dans la synthèse comme branche « prompt-based » des FM. Option intéressante en phase QC : pseudo-masques SAM guidés pour corriger des bordures de polygones CLC.
