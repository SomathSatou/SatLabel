# Learning Aerial Image Segmentation From Online Maps (Kaiser et al., 2017)

**Venue** : IEEE TGRS | **Lien** : https://doi.org/10.1109/TGRS.2017.2719738 | **Clé bib** : `kaiser2017-osm`

## 1. Résumé

Article fondateur de l'étiquetage par carte collaborative : apprendre à segmenter des images aériennes en utilisant OpenStreetMap rasterisé comme vérité terrain, **sans aucune annotation manuelle**.

## 2. Méthode / contribution

- Rasterisation des couches OSM (bâtiments, routes, eau, forêts…) en masques de segmentation alignés sur l'imagerie
- Entraînement d'un réseau de segmentation end-to-end sur labels OSM bruités
- Stratégies de robustesse au bruit de label : filtrage des classes, pondération, co-enseignement
- Évaluation contre vérité terrain manuelle : la qualité atteinte surpasse l'attendu vu le bruit des labels

## 3. Données utilisées

Imagerie aérienne haute résolution + OpenStreetMap (licence ODbL) — même paradigme que notre couche linéaire.

## 4. Métriques et résultats

IoU/F1 par classe ; les classes linéaires denses et bien couvertes par OSM (routes majeures, eau) s'apprennent bien ; les classes à couverture OSM hétérogène souffrent.

## 5. Limites

- Le bruit OSM varie fortement selon la région (complétude communautaire inégale)
- Travail sur imagerie aérienne ~1 m, pas S2 10 m — à 10 m les routes fines ne sont plus résolubles, seules les voies majeures et axes larges le sont
- Pas de métrique d'incertitude sur la complétude OSM

## 6. Pertinence pour SatLabel

Justification académique directe de notre design CLC+OSM : l'article prouve qu'une source cartographique gratuite et bruitée suffit à entraîner de bons segmenteurs. À citer pour défendre la rasterisation OSM des réseaux routier/hydro comme masques séparés — et pour documenter honnêtement le bruit attendu dans la datasheet.
