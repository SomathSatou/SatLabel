# CORINE Land Cover — méthodologie et nomenclature (Bossard et al., 2000 + docs CLC 2018)

**Venue** : EEA Technical Report No 40 | **Lien** : https://land.copernicus.eu/ (Copernicus Land Monitoring Service) | **Clé bib** : `bossard2000-corine`

## 1. Résumé

Référence méthodologique du projet : CORINE Land Cover est l'inventaire européen d'occupation/utilisation du sol, hiérarchique à 3 niveaux (5 classes niveau 1 → 44 niveau 3), produit par photo-interprétation à **unité cartographique minimale de 25 ha**.

## 2. Méthode / contribution

- Nomenclature hiérarchique : niveau 1 = artificial surfaces, agricultural areas, forests/semi-natural, wetlands, water bodies
- Millésimes : 1990, 2000, 2006, 2012, 2018 (le nôtre) ; vecteur polygones + raster 100 m
- CLC distingue occupation (land cover) et usage (land use) — d'où des classes mixtes comme « discontinuous urban fabric »

## 3. Données utilisées

Photo-interprétation d'imagerie satellitaire par les pays membres ; CLC 2018 couvre 39 pays dont la France métropolitaine intégralement.

## 4. Métriques et résultats

Précision thématique rapportée ~85 % au niveau 1, dégradée aux niveaux fins ; MMU 25 ha / largeur minimale 100 m → les éléments fins (routes, ruisseaux, haies, petits lotissements) sont absorbés dans la matrice.

## 5. Limites

- **Pas de classes linéaires fines** : les routes n'existent qu'en classe 122 (réseaux routiers/ferroviaires et terrains associés) si la surface ≥ MMU — d'où notre complément OSM
- Millésime : CLC 2018 doit être apparié à de l'imagerie S2 ~2018 pour éviter le décalage temporel
- Lissage des frontières → bruit de label en bordure de polygone, quantifiable dans le benchmark

## 6. Pertinence pour SatLabel

La taxonomie choisie. Décisions à consigner : niveau de hiérarchie retenu (niveau 2 ~15 classes recommandé pour v1 — équilibre précision/apprenabilité), année d'imagerie alignée 2018, et traitement des « no-label » en bordure de polygone.
