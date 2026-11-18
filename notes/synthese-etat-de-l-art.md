# Synthèse de l'état de l'art — Étiquetage de zones sur imagerie satellite

**Projet** : SatLabel | **Date** : 2026-11-10 | **Base** : 29 entrées `biblio/satlabel.bib`, 23 notes `notes/articles/`

## 1. Problème posé

Étiqueter des zones (urbain, rural, agriculture, forêt, eau, réseaux routier/hydrographique, mer) dans de l'imagerie Sentinel-2 pour constituer un dataset réutilisable (visée : génération de cartes, publication). Trois tâches de la littérature s'articulent :

- **Scene classification** : une ou plusieurs classes par tuile entière (EuroSAT, BigEarthNet multi-label)
- **Segmentation sémantique** : une classe par pixel (DeepGlobe, LoveDA, FLAIR, cartes de référence reBEN)
- **Extraction linéaire** : routes/rivières en objets fins — non résolubles à 10 m en approche purement radiométrique (`demir2018-deepglobe` montre que ça l'est à ~50 cm)

## 2. Familles de méthodes

| Famille | Représentants | Coût GPU | Qualité attendue | Rôle dans notre benchmark |
|---|---|---|---|---|
| Classique | RF/XGBoost sur bandes + indices | Faible | Plancher (pas de contexte spatial) | Baseline coût nul |
| Scene classification | ResNet-50, EfficientNet, ViT-S | Moyen | Référence multi-label (`papoutsis2022-benchmarking`) | Coeur du tableau |
| Segmentation CNN | U-Net, DeepLabv3+ | Moyen-haut | Forte sur frontières, sensible au bruit CLC | Baselines segmentation |
| Segmentation ViT | SegFormer B0-B2 | Moyen | SOTA classique, batch limité en 8 Go | Comparatif CNN↔attention |
| FM zero-shot | RemoteCLIP | Nul (inférence) | Plafond bas mais sans entraînement | Plancher qualité/coût |
| FM linear probe | SeCo, SatMAE, Prithvi, Clay | Faible | Bon rapport qualité/coût (connu) | Candidat principal 4060 |
| FM fine-tune partiel | SatMAE, Prithvi, TerraMind | Élevé (Colab) | SOTA potentiel (PANGAEA : `jakubik2025-terramind`) | Borne qualité haute |
| SAM adapté | RSPrompter/GeoSAM | Moyen | Hors cible : instances VHR, pas zones 10 m | Cité, non benchmarké |

Constat de la littérature : (1) le pré-entraînement EO-natif bat le backbone ImageNet à budget égal (`lane2025-genealogy`, `manas2021-seco`) ; (2) l'écart FM↔supervisé se réduit en full-label regime (`xiao2024-foundation`) ; (3) l'efficacité prime sur la taille (`papoutsis2022-benchmarking`).

## 3. Datasets candidats

| Dataset | Imagerie | Labels | Adéquation SatLabel |
|---|---|---|---|
| reBEN / BigEarthNet v2.0 | S2 12 bandes | CLC 19 multi-label + carte pixel | **Support principal** : taxonomie CLC, split géo, ~59 Gio |
| BigEarthNet v1 | S2 | CLC 19 multi-label | Comparabilité publications (labels plus bruités) |
| EuroSAT | S2 RGB | 10 classes scène | Debug pipeline / baseline rapide |
| SEN12MS | S1+S2 | IGBP 500 m | Non (granularité) — modèle d'extension SAR v2 |
| ESA WorldCover | produit 10 m | 11 classes | **Validation croisée** des labels CLC |
| Dynamic World | produit 10 m | 9 classes, probabiliste | Validation croisée + pseudo-labels possibles |
| CLC 2018 + OSM (propre) | — | CLC 44 niv. + linéaires | **Notre dataset cible** France |
| FLAIR | aérien 20 cm + S2 | 19 classes IGN | Extension haute résolution v2+ |

## 4. Taxonomie : décision tranchée

- **Niveau CLC 2 (~15 classes) en v1** : le niveau 3 (44 classes) cumule classes rares et frontières douteuses à 10 m ; le niveau 1 (5 classes) perd la distinction urban dense/diffus et types de cultures qui fait la valeur du dataset. La nomenclature 19 classes de BigEarthNet/reBEN (dérivée CLC niv. 3 simplifié) est la référence de comparaison — on s'y aligne pour rendre le benchmark transférable.
- **Canaux OSM séparés** : `highway`, `railway`, `waterway`, `natural=water/coastline` rasterisés en masques propres (approche `kaiser2017-osm`). Ne pas les fusionner dans CLC : un pixel peut être à la fois « urban fabric » et « road ».
- **No-label explicite** : canal « hors CLC » en bordure de polygone pour quantifier le bruit de lissage.

## 5. Métriques de référence (alignées sur la littérature)

- Classification multi-label : mAP, F1/F2 micro et macro (convention `sumbul2019-bigearthnet`, `papoutsis2022-benchmarking`)
- Segmentation : mIoU + IoU par classe + F1 frontière si disponible
- Coûts : VRAM pic, temps d'entraînement, images/s inférence, paramètres, heures de préparation des données — colonnes fixes de `benchmark/resultats.csv`

## 6. Paramètres fixes par la synthèse

- **Tuile : 256×256 px à 10 m** (2,56 km) — compromis contexte/batch sur 8 Go, standard des datasets (SEN12MS 256, reBEN ~1,2 km→redécoupage possible)
- **Split spatial** obligatoire (algorithme de `clasen2025-reben` comme modèle) : le split aléatoire de BigEarthNet v1 surestime les scores
- **Année d'imagerie alignée sur CLC 2018** pour le dataset propre (le millésime est la source de bruit temporel documentée, cf. `bossard2000-corine`)
- **Toutes bandes stockées** : RGB+NIR+SWIR (6 bandes) compatible Prithvi ; les modèles RGB-only prennent leur sous-ensemble

## 7. Hypothèses que le benchmark devra trancher

1. Sur BigEarthNet sous-échantillonné (~20 k patches), un FM EO-natif en linear probe bat-il un ResNet-50 fine-tuné en qualité/coût ?
2. En segmentation sur cartes de référence reBEN, U-Net vs SegFormer-B2 : l'attention compense-t-elle le lissage CLC ou l'amplifie-t-elle ?
3. Le zero-shot RemoteCLIP fournit-il un signal utilisable pour la détection de tuiles à revue humaine ?
4. Quelle famille produit le meilleur compromis qualité/coût comme **ré-étiqueteur** de nos futures tuiles France (pseudo-labels v2) ?

## 8. Limites de cette synthèse

- Leaderboards BigEarthNet parfois non comparables entre papiers (splits, métriques hétérogènes)
- Les FM post-2024 évoluent vite ; la biblio est évolutive (workflow `/sat-research add-paper`)
- Peu de littérature mesure le coût réel en heures-GPU — d'où l'importance de notre tableur
