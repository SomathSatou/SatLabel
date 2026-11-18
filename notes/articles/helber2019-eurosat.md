# EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification (Helber et al., 2019)

**Venue** : IEEE JSTARS | **Lien** : https://doi.org/10.1109/JSTARS.2019.2918242 | **Clé bib** : `helber2019-eurosat`

## 1. Résumé

Le « MNIST de la télédétection » : 27 000 patchs Sentinel-2 RGB 64×64 px en 10 classes d'occupation du sol sur l'Europe. Référence pour la scene classification simple.

## 2. Méthode / contribution

- Patchs extraits de tuiles S2, une seule classe par patch (annual crop, forest, herbaceous vegetation, highway, industrial, pasture, permanent crop, residential, river, sea/lake)
- Baselines CNN (ResNet-50, GoogLeNet) ~98 % accuracy
- Nomenclature inspirée de CLC mais très simplifiée

## 3. Données utilisées

Sentinel-2 RGB seulement, Europe entière.

## 4. Métriques et résultats

Accuracy globale ; les confusions résident highway↔résidentiel et rivière↔highway — signe que les classes linéaires à 10 m sont déjà difficiles en scene-level.

## 5. Limites

- RGB uniquement, une classe par patch, tâche presque saturée (~98-99 % SOTA) → peu discriminante aujourd'hui
- Pas de labels pixel-level, pas adaptée à la segmentation

## 6. Pertinence pour SatLabel

Baseline rapide pour valider le pipeline d'entraînement avant BigEarthNet (overfit/debug en 5 min sur 4060). Son échec sur highway/river à 10 m confirme empiriquement le besoin de couches OSM séparées — argument direct pour notre architecture multi-label CLC+OSM.
