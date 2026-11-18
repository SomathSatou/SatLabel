# U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015)

**Venue** : MICCAI | **Lien** : https://doi.org/10.1007/978-3-319-24574-4_28 | **Clé bib** : `ronneberger2015-unet`

## 1. Résumé

Architecture encodeur-décodeur avec skip-connections devenue le standard universel de la segmentation sémantique — y compris la télédétection, où elle est la baseline quasi systématique.

## 2. Méthode / contribution

- Chemin contractant (contexte) + chemin expansif (localisation) avec concaténation des features de même résolution
- Data augmentation forte pour compenser le peu de données
- Entraînable de bout en bout sur patches, inférence par tuiles chevauchantes

## 3. Données utilisées

À l'origine : imagerie biomédicale (cellules). En RS : omniprésente dans les baselines DeepGlobe, LoveDA, FLAIR.

## 4. Métriques et résultats

SOTA segmentation fine avec peu de données en 2015 ; aujourd'hui baseline de référence à battre.

## 5. Limites

- Réceptif limité vs transformers ; pas de modélisation longue distance
- Sur RS multispectral, nécessite adaptation de la couche d'entrée (12 bandes vs 3)

## 6. Pertinence pour SatLabel

Baseline segmentation n°1 du benchmark : coût connu, tient en 8 Go VRAM à 256 px, bien supportée par TorchGeo. Référence pour mesurer l'apport (ou non) des architectures avancées.
