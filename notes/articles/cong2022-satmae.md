# SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery (Cong et al., 2022)

**Venue** : NeurIPS | **Lien** : arXiv:2207.08051 | **Clé bib** : `cong2022-satmae`

## 1. Résumé

Adaptation du Masked Autoencoder au multispectral/temporel : les bandes spectrales et les dates sont groupées en « spectral/temporal tokens » avec encodage dédié — jusqu'à +14 % sur classification d'occupation du sol vs MAE vanilla.

## 2. Méthode / contribution

- Embedding spectral + temporel explicite (les bandes ne sont pas de simples canaux)
- Deux variantes : SatMAE (temporel) et SatMAE++ (multi-échelle)
- Pré-entraînement sur fMoW-Sentinel (~700 k tuiles S2)

## 3. Données utilisées

fMoW-Sentinel (S2 13 bandes) ; éval : fMoW, BigEarthNet, RESISC, segmentation sur datasets standard.

## 4. Métriques et résultats

+14 % gains rapportés en land cover vs baselines ; ~86 % mAP sur BigEarthNet (ViT-L) dans les leaderboards récents.

## 5. Limites

- ViT-L : full fine-tuning irréaliste sur 8 Go — linear probe/adaptateurs uniquement en local
- Résolution d'entrée fixe (224) ; patchs 120 px BigEarthNet nécessitent resize

## 6. Pertinence pour SatLabel

Candidat FM n°1 du benchmark (pré-entraîné nativement sur S2 multispectral). Protocole : linear probe en local → fine-tuning partiel sur Colab si le probe est prometteur. Son encodage spectral est la bonne réponse à notre choix « toutes bandes stockées ».
