# FLAIR: a Country-Scale Land Cover Semantic Segmentation Dataset from Multi-Source Optical Imagery (Garioud et al., 2023)

**Venue** : NeurIPS 2023 Datasets & Benchmarks | **Lien** : https://arxiv.org/abs/2310.13336 | **Clé bib** : `garioud2023-flair`

## 1. Résumé

Dataset de segmentation pays-échelle de l'IGN : imagerie aérienne ~20 cm sur la France entière, 19 classes, avec fusion multi-source (aérien + Sentinel-2 en modalité temporelle co-enregistrée). Le dataset français le plus proche de notre objectif final.

## 2. Méthode / contribution

- ~77 000 patchs 512×512 px issus de la BD Ortho IGN, labels produits semi-automatiquement depuis la BD TOPO puis contrôlés
- Version FLAIR-HUB incluant séries temporelles S2 + élévation + données spectrales
- Baselines fournies ; challenge IGN ouvert (segmentation + adaptation domaine)

## 3. Données utilisées

Orthophotos IGN 20 cm (IR inclus), Sentinel-2 en série temporelle, métadonnées de date/heure de capture exploitées comme modalité.

## 4. Métriques et résultats

mIoU par classe ; montre l'apport significatif des métadonnées temporelles et de la fusion aérien+satellite.

## 5. Limites

- Nécessite l'accès aux données IGN et des volumes importants ; résolution 20 cm ≠ 10 m — les modèles ne transfèrent pas directement entre les deux échelles
- Nomenclature IGN, pas CLC — mapping nécessaire pour comparer

## 6. Pertinence pour SatLabel

Référence pour l'extension haute résolution (v2+) : démontre qu'un pipeline pays-échelle de bout en bout est faisable en France, et fournit un modèle de datasheet/organisation. Leur approche « labels dérivés d'une base cartographique existante contrôlée » est exactement notre stratégie CLC/OSM — à un niveau de qualité supérieur grâce au contrôle expert IGN.
