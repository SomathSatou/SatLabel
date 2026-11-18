# Foundation models multimodaux et récents : CROMA, SkySense, Clay

Note de regroupement — détails dans `satlabel.bib`.

## 1. CROMA (`fuller2023-croma`, NeurIPS 2023)

Contrastive Radar-Optical Masked Autoencoder : fusionne Sentinel-1 SAR et Sentinel-2 optique via double MAE + alignement contrastif inter-modalités. ~88 % mAP BigEarthNet (ViT-L). Pertinent pour l'extension S1 de SatLabel v2 — la seule famille exploitant le SAR disponible gratuitement.

## 2. SkySense (`guo2024-skysense`, CVPR 2024)

FM multi-modal entraîné sur optique haute rés + S2 multi-temporel + SAR : ~89 % mAP BigEarthNet, proche SOTA. Modèle propriétaire (Alibaba) — citable mais poids non publiés : référence de leaderboard, pas un candidat d'expérimentation.

## 3. Clay (`clay2024-model`)

FM open-source (code + poids) pré-entraîné sur stack NAIP/Landsat/Sentinel/DEM ; orienté embeddings réutilisables et fine-tuning léger. Benchmark ISPRS 2025 (Sumatra) : Clay > Prithvi > U-Net++ en mIoU sur LULC 12 classes. Candidat FM intéressant car entièrement ouvert et conçu pour la customisation.

## 4. Positionnement pour le benchmark

| Modèle | Ouvert ? | Modalités | Rôle SatLabel |
|---|---|---|---|
| CROMA | Oui | S1+S2 | Candidat extension v2 |
| SkySense | Non | multi | Référence leaderboard seulement |
| Clay | Oui | multi-stack | Candidat benchmark (priorité moyenne) |
