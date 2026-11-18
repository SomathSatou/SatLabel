# Deep learning in environmental remote sensing: Achievements and challenges (Yuan et al., 2020)

**Venue** : Remote Sensing of Environment | **Lien** : https://doi.org/10.1016/j.rse.2020.111716 | **Clé bib** : `yuan2020-environmental`

## 1. Résumé

Revue systématique du deep learning pour les applications environnementales : occupation du sol, agriculture, hydrologie, atmosphère. Insiste sur les verrous liés aux propriétés physiques des données EO (spectral, spatial, temporel).

## 2. Méthode / contribution

- Organisation par application environnementale plutôt que par architecture
- Analyse des propriétés distinctives : multi-spectral/multi-modal, séries temporelles, résolutions hétérogènes, anisotropie spatiale
- Discussion des approches physiquement informées (physics-guided ML)

## 3. Données utilisées

Revue — pas de données propres. Couvre MODIS, Landsat, Sentinel-1/2, données radar et LIDAR.

## 4. Métriques et résultats

Pas de benchmark chiffré propre ; l'article consolide les constats : le DL dépasse les méthodes classiques dès que les labels sont suffisants, mais la généralisation géographique reste le point faible.

## 5. Limites

- Antérieur aux foundation models et à l'auto-supervisé à grande échelle
- Traite peu la segmentation dense à l'échelle pays (focus applications globales/météo)

## 6. Pertinence pour SatLabel

Justifie académiquement le choix Sentinel-2 multi-spectral (au-delà du RGB) et la dimension temporelle (composite saisonnier v1 → série v2). Argument à citer pour le stockage des 12 bandes et l'exploitation d'indices spectraux.
