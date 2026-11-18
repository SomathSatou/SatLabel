# RemoteCLIP: A Vision Language Foundation Model for Remote Sensing (Liu et al., 2024)

**Venue** : IEEE TGRS | **Lien** : arXiv:2306.11029 | **Clé bib** : `liu2024-remoteclip`

## 1. Résumé

Adaptation de CLIP à la télédétection via un dataset d'apprentissage construit par rétro-ingénierie des labels de 17 datasets RS existants en paires image-texte. Permet la classification **zero-shot** par prompts textuels.

## 2. Méthode / contribution

- Alignement contrastif image↔texte sur ~800 k paires RS
- Backbones ResNet-50/ViT-B/ViT-L ; l'encodeur image seul est aussi un bon backbone SSL
- Capacité retrieval image↔texte utile pour l'indexation

## 3. Données utilisées

Datasets RS publics convertis en captions (EuroSAT, BigEarthNet labels, etc.).

## 4. Métriques et résultats

Zero-shot : ~70-80 % EuroSAT selon prompts — en dessous du supervisé mais sans aucun entraînement ; linear probe compétitif.

## 5. Limites

- Scene-level uniquement : pas de sortie dense/segmentation native
- La qualité zero-shot dépend fortement de la formulation des prompts de classe
- RGB centré

## 6. Pertinence pour SatLabel

Outil du **baseline coût minimal absolu** : étiqueter des tuiles par prompt (« a satellite image of urban fabric / cropland… ») sans entraînement = plancher qualité/coût à 0 h GPU. Usage QC potentiel : cross-check zero-shot vs labels CLC pour repérer les tuiles suspectes à revue humaine.
