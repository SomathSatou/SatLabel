# Dynamic World, Near real-time global 10 m land use land cover mapping (Brown et al., 2022)

**Venue** : Scientific Data (Nature) | **Lien** : https://doi.org/10.1038/s41597-022-01307-4 | **Clé bib** : `brown2022-dynamicworld`

## 1. Résumé

Produit LULC global à 10 m quasi temps réel : chaque nouvelle image Sentinel-2 est classée pixel par pixel en 9 classes (water, trees, grass, flooded vegetation, crops, shrub/scrub, built, bare, snow/ice) via un modèle entraîné sur 5 milliards de pixels annotés manuellement.

## 2. Méthode / contribution

- Fully Convolutional NN (inspiré U-Net) appliqué en continu sur le stream S2
- Annotation massive par experts via plateforme dédiée — la vraie innovation est la boucle de labellisation
- Sorties probabilistes par classe disponibles dans Google Earth Engine (collection `GOOGLE/DYNAMICWORLD/V1`)

## 3. Données utilisées

Sentinel-2 L1C global, 2015- ; vérité terrain : pixels pointillés annotés par consensus d'experts.

## 4. Métriques et résultats

Accord avec annotateurs ~99 % sur classes dominantes ; comparaison favorable à ESA WorldCover et à Globeland30 ; probabilités calibrées exploitables comme soft labels.

## 5. Limites

- 9 classes seulement, pas de hiérarchie CLC ; probabilités par pixel indépendantes (pas de contexte temporel exploité directement)
- Modèle propriétaire (entraînement non public), mais probabilités accessibles → réutilisables comme labels faibles

## 6. Pertinence pour SatLabel

Trois usages : (1) référence de comparaison/validation croisée de nos labels CLC+OSM, (2) source possible de pseudo-labels probabilistes, (3) preuve qu'un entraînement pixel-level à l'échelle planétaire sur S2 est industriellement viable — borne supérieure de ce qu'on peut viser modestement.
