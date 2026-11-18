# SEN12MS — A Curated Dataset of Georeferenced Multi-Spectral Sentinel-1/2 Imagery (Schmitt et al., 2019)

**Venue** : ISPRS Annals | **Lien** : https://doi.org/10.5194/isprs-annals-IV-2-W7-153-2019 | **Clé bib** : `schmitt2019-sen12ms`

## 1. Résumé

Dataset multi-modal : ~180 000 triplets de patchs Sentinel-1 SAR (VV/VH) + Sentinel-2 multispectral + cartes d'occupation du sol MODIS (IGBP), couverture mondiale et toutes saisons.

## 2. Méthode / contribution

- Association automatique S1 GRD ↔ S2 ↔ produit LULC MODIS/IGBP par géoréférencement
- Objectif : promouvoir la fusion SAR+optique et l'apprentissage faiblement supervisé
- Patchs 256×256 px à 10 m

## 3. Données utilisées

Sentinel-1 GRD, Sentinel-2 L1C (nuages présents — pas de filtrage strict), MODIS Land Cover (IGBP 500 m).

## 4. Métriques et résultats

Baselines de classification fournies ; démontre que la fusion S1+S2 aide surtout sous nuages et en saison défavorable.

## 5. Limites

- Labels IGBP à 500 m : incohérents avec la précision 10 m des images → bruit massif en bordure de classes
- Nuages non filtrés (peut être une feature : entraînement robuste)
- Taxonomie IGBP ≠ CLC → pas directement notre nomenclature

## 6. Pertinence pour SatLabel

Pas le support du benchmark principal (mauvaise granularité de labels), mais deux enseignements : (1) la fusion SAR+optique pour l'extension v2, (2) un exemple de pipeline d'association automatique image↔produit LULC existant — notre pipeline CLC/OSM applique la même idée avec des labels plus précis.
