# Foundation Models for Generalist Geospatial Artificial Intelligence — Prithvi (Jakubik et al., 2023)

**Venue** : arXiv (IBM/NASA) | **Lien** : https://arxiv.org/abs/2310.18660 | **Clé bib** : `jakubik2023-prithvi`

## 1. Résumé

Prithvi : ViT-MAE pré-entraîné sur 1 M d'échantillons Harmonized Landsat-Sentinel-2 (HLS) **6 bandes** contiguës, avec encodage spatio-temporel. Open-source (poids sur Hugging Face, terratorch) → le FM le plus facile à faire tourner sur une 4060.

## 2. Méthode / contribution

- MAE à masquage tube spatio-temporel ; patchs 3D (temps × espace)
- 6 bandes : BLEU/vert/rouge/NIR/SWIR1/SWIR2 — sous-ensemble standard compatible avec notre option « RGB+NIR+SWIR »
- Évalué en fine-tuning : flood mapping, burn scars, LULC multi-temporel

## 3. Données utilisées

HLS 30 m (Landsat+S2 harmonisés) mondial — résolution effective 30 m, plus grossière que notre S2 10 m.

## 4. Métriques et résultats

SOTA ou proche sur les tâches de démo IBM/NASA ; le fine-tuning léger (décodeur seul) donne déjà des résultats compétitifs.

## 5. Limites

- Entraîné à 30 m → question ouverte sur la transférabilité à 10 m natif (downsampling attendu)
- 6 bandes → on stocke 12 mais n'en servirait que 6 pour ce modèle
- Backbones ViT-B/Prithvi-100M : fine-tuning partiel faisable, complet juste à la limite

## 6. Pertinence pour SatLabel

Candidat FM n°2 : le plus opérationnel (terratooth/HF, communauté active, tutoriels segmentation). Protocole : tête U-Net légère sur features Prithvi gelées (fit 8 Go), puis dégeler quelques blocs sur Colab. À comparer directement contre SatMAE dans le tableau.
