# TerraMind: Large-Scale Generative Multimodality for Earth Observation (Jakubik et al., 2025)

**Venue** : ICCV 2025 | **Lien** : https://arxiv.org/abs/2504.11171 | **Clé bib** : `jakubik2025-terramind`

## 1. Résumé

Premier modèle génératif **any-to-any** pour l'observation de la Terre (IBM + ESA Φ-lab) : pré-entraîné sur 9 M d'échantillons multi-modaux (S1, S2, DEM, LULC, NDVI…) avec fusion précoce double échelle (tokens + pixels). SOTA sur le benchmark communautaire PANGAEA — seul FM à battre les U-Net spécialisés.

## 2. Méthode / contribution

- Tokenizeurs par modalité + encodeur commun : chaque modalité peut en générer d'autres
- « Thinking in Modalities » : génère des données artificielles auxiliaires pendant le fine-tuning/inférence pour booster la sortie (ex. « penser land cover » pour cartographier l'eau)
- Modèles et code open-source : `huggingface.co/ibm-esa-geospatial`, `github.com/ibm/terramind`

## 3. Données utilisées

Stack multi-modal incluant S2 optique, S1 SAR, copernicus DEM, LULC products.

## 4. Métriques et résultats

PANGAEA : TerraMindv1-B > tous les GeoFM d'au moins +3 pts mIoU moyen ; supérieur aux U-Net task-specific — un tournant : les FM dépassent les architectures dédiées en segmentation.

## 5. Limites

- Entrées standard 224×224, patchs 16×16 — le resampling de nos tuiles 256 → 224 est à évaluer
- TiM et multimodalité complète demandent les autres modalités (S1, DEM) qu'on n'a pas en v1
- Full fine-tuning hors budget local ; poids gelés + décodeur OK

## 6. Pertinence pour SatLabel

Candidat FM le plus récent du benchmark — prioritaire car (1) il intègre des modalités LULC en entrée/sortie (alignement direct avec notre dataset), (2) open-source. À évaluer en mode « features gelées + décodeur léger » sur 4060/Colab.

## 7. Note Thomas
lien vers le code
https://github.com/ibm/terramind

Utilise des sources de donnée multiple et hétérogène, image réel, pixel et texte pour entrainer un model qui permet la génération de chacun de ces types de donnée. 

Les images réel d'une même coordonnée avec différents dataset avec du patch embbeding, des image pixélisé avec des couleurs uniformisé 

Gros indice pour l'enchanted datasetn l'encodage-décodage ajoute du bruit dans les images et permet d'avoir un dataset plus important
![[Pasted image 20261125205800.png]]

Peut suffire a lui seul pour l'amélioration du dataset, a voir si on pourrais pas avec un simple fine tuning générer les images étiqueté pour des photos satellite random 

A lire absolument, très bonne présentation des concepts sans être optus.

J'ai pas regarder les détails technique mais l'utilisation d'un autre type de données avec une efficacité importante et ou un esthétique pourrais déjà justifier en soit d'un publication 