# Scale-MAE: A Scale-Aware Masked Autoencoder for Multiscale Geospatial Representation Learning (Reed et al., 2023)

**Venue** : ICCV | **Lien** : arXiv:2212.14532 | **Clé bib** : `reed2023-scalemae`

## 1. Résumé

MAE conscient de l'échelle : encode le ground sample distance dans la représentation et masque selon l'échelle — améliore les transferts entre capteurs de résolutions différentes.

## 2. Méthode / contribution

- Ground positional encoding basé sur la résolution réelle (m/px), pas sur la position dans la grille
- Décodeur Laplacien : reconstruit progressivement basse→haute fréquence
- Pré-entraînement mixte multi-résolution (fMoW RGB haute rés + datasets divers)

## 3. Données utilisées

Pré-entraînement principalement RGB haute résolution ; éval classification + segmentation multi-échelle.

## 4. Métriques et résultats

+1,7 % mIoU en segmentation vs MAE ; ~88 % mAP BigEarthNet (ViT-L) — meilleur quand la résolution varie entre pré-entraînement et aval.

## 5. Limites

- RGB seulement → sous-exploite le multispectral S2
- ViT-L → mêmes contraintes VRAM que SatMAE

## 6. Pertinence pour SatLabel

Candidat FM comparatif : teste l'hypothèse « la conscience d'échelle aide à transférer entre les 10-20-60 m des bandes S2 et l'aérien futur ». À mettre dans la famille FM du benchmark en second rang après SatMAE/Prithvi.
