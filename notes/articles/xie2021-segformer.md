# SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers (Xie et al., 2021)

**Venue** : NeurIPS | **Lien** : arXiv:2105.15203 | **Clé bib** : `xie2021-segformer`

## 1. Résumé

Encodeur ViT hiérarchique (MiT, sans position encoding) + décodeur MLP tout-simple : meilleur compromis performance/efficacité de sa génération, disponible en variantes B0→B5 dont B0-B2 accessibles sur 8 Go.

## 2. Méthode / contribution

- Encodeur transformer pyramidale multi-échelle avec attention à séquence réduite (efficient attention)
- Pas de positional encoding → robuste au changement de résolution test/train (utile : entraîner 256, inférer plus grand)
- Décodeur MLP minimaliste agrégeant les 4 échelles

## 3. Données utilisées

Cityscapes, ADE20K, COCO-Stuff ; en RS : devenu baseline standard des challenges récents (LoveDA, OpenEarthMap).

## 4. Métriques et résultats

84 % mIoU Cityscapes (B5) ; en RS, bat souvent DeepLabv3+ à paramètres comparables sur classes à frontières fines.

## 5. Limites

- Backbone pré-entraîné ImageNet RGB → domain gap satellite ; résultats meilleurs avec pré-entraînement EO
- B3+ dépasse le budget VRAM 8 Go en entraînement 256×256 (sauf batch minuscule)

## 6. Pertinence pour SatLabel

Candidat transformer « raisonnable » de la famille segmentation : B0/B2 réalisables sur la 4060, et comparaison directe U-Net (CNN pur) vs SegFormer (ViT+MLP) → éclaire le débat conv vs attention dans notre synthèse.
