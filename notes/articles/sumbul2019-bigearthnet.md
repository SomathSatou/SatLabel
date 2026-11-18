# BigEarthNet: A Large-Scale Benchmark Archive for Remote Sensing Image Understanding (Sumbul et al., 2019)

**Venue** : IGARSS 2019 | **Lien** : https://doi.org/10.1109/IGARSS.2019.8900532 | **Clé bib** : `sumbul2019-bigearthnet`

## 1. Résumé

Le premier dataset Sentinel-2 à grande échelle : 590 326 patchs multi-labels dérivés de CORINE Land Cover 2018, couvrant 10 pays européens. C'est le dataset de benchmark principal de SatLabel.

## 2. Méthode / contribution

- 125 tuiles S2 (L1C corrigées par sen2cor) → patchs de 120×120 px (10 m), 60×60 (20 m), 20×20 (60 m)
- Labels multi-labels : chaque patch reçoit l'ensemble des classes CLC présentes (nomenclature initiale à 43 classes, puis réduite à 19 en BigEarthNet-19)
- Démonstration qu'un CNN shallow entraîné sur BigEarthNet bat un CNN ImageNet en transfert

## 3. Données utilisées

Sentinel-2 niveau 1C→2A (sen2cor), juin 2017 – mai 2018 ; CLC 2018 comme source de labels.

## 4. Métriques et résultats

Classification multi-label : métriques F2 micro/macro, précision/rappel par classe. Les classes rares (brûlés, zones humides) restent faibles — déséquilibre marqué.

## 5. Limites

- Bruit de labels connu (patches couvrant plusieurs polygones CLC, millésime, MMU 25 ha) — corrigé dans reBEN/v2.0
- Labels au niveau scène, pas de carte pixel-level dans la v1
- Split original par patch adjacents → fuite spatiale, corrigée dans reBEN

## 6. Pertinence pour SatLabel

Support du benchmark phase 2 : labels CLC exactement dans notre taxonomie, bandes S2 complètes, scale adapté à une 4060 via sous-échantillonnage. Utiliser de préférence reBEN/v2.0 (cartes pixel-level + split géographique) avec BigEarthNet v1 comme référence historique pour comparer aux publications.
