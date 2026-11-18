# Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation — DeepLabv3+ (Chen et al., 2018)

**Venue** : ECCV | **Lien** : arXiv:1802.02611 | **Clé bib** : `chen2018-deeplabv3plus`

## 1. Résumé

Combine ASPP (atrous spatial pyramid pooling) pour le contexte multi-échelle et un décodeur léger pour les frontières fines — longtemps SOTA de la segmentation, encore très utilisé en RS.

## 2. Méthode / contribution

- Convolations atrous à plusieurs taux + pooling pyramidal → champ réceptif large sans perdre la résolution
- Décodeur refine les contours (là où U-Net est plus simple)
- Backbones Xception/ResNet ; depthwise separable convs pour l'efficacité

## 3. Données utilisées

PASCAL VOC, Cityscapes ; en RS : fréquent dans les pipelines DeepGlobe et les publications LULC.

## 4. Métriques et résultats

mIoU 89 % PASCAL VOC (2018) ; en RS donne typiquement +1-3 mIoU vs U-Net vanille selon le dataset, au prix d'un coût mémoire supérieur.

## 5. Limites

- Plus lourd que U-Net à l'entraînement ; le décodeur atrous coûte en VRAM à grande taille d'entrée
- Conçu pour RGB — adaptation multispectral nécessaire

## 6. Pertinence pour SatLabel

Baseline segmentation n°2 : intéressant précisément pour la frontière fine entre zones — là où CLC lisse les bords, évaluer si le décodeur ASPP se laisse tromper ou au contraire régularise. Point de comparaison crédible en publication.
