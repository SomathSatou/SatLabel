# Journal d'expériences — SatLabel

Format des entrées (workflow `/sat-research journal`) :

```
## YYYY-MM-DD — <titre>
- **Objectif** :
- **Config** : dataset / modèle / hyperparamètres / env (4060 | Colab T4 | Kaggle P100)
- **Résultat brut** : métriques, logs
- **Interprétation** : (séparée du résultat — cf. rigueur recherche)
- **Prochaine étape** :
```

---

## 2026-11-10 — Initialisation du projet

- **Objectif** : cadrage complet du projet et premier état de l'art
- **Config** : session de cadrage (skill grill-me, 4 salves) → mégaplan
- **Résultat brut** : structure projet créée, 2 skills globaux (`sat-research`, `grill-me`), biblio 29 entrées, 23 notes d'articles, synthèse, 16 méthodes candidates au benchmark
- **Interprétation** : le couple Sentinel-2 + CLC 2018 + couches OSM est cohérent avec la littérature (BigEarthNet/reBEN, Kaiser et al. 2017) ; la contrainte 4060 oriente vers linear probe + fine-tuning partiel via Colab
- **Prochaine étape** : setup env Python (conda/mamba pour GDAL), sous-ensemble reBEN, baseline RF + ResNet-50

---

## 2026-11-10 — Phase 2 : env WSL2 + sous-ensemble GeoBench-2 + baselines RF/ResNet-50

- **Objectif** : milestone 1 du benchmark (§4) — environnement reproductible, sous-ensemble BENv2, deux premières baselines
- **Config** : WSL2 Ubuntu 24.04 + venv `~/venvs/satlabel` (Python 3.12, `uv`, lock dans `code/requirements-lock.txt`) ; sous-ensemble GeoBench-2 `m-bigearthnetv2` (tortilla 9,1 Go ; 20 000 train / 4 000 val / 4 000 test ; 19 classes CLC plates) ; RF 300 arbres sur 27 features (moyenne+std des 12 bandes + NDVI/NDWI/NDBI) ; ResNet-50 timm RGB ImageNet, batch 128, AdamW lr 3e-4, AMP bf16, early stop patience 5 (arrêt epoch 9, best epoch 4)
- **Résultat brut** : RF — mAP_macro=0,539 / mAP_micro=0,754 / F1_micro=0,629 (train 0,2 min CPU, 11 581 img/s) ; ResNet-50 — mAP_macro=0,603 / mAP_micro=0,791 / F1_micro=0,701 (train 12,3 min, VRAM pic 2,1 Go, 276 img/s). Lignes dans `benchmark/resultats.csv`, logs TensorBoard dans `benchmark/logs/` (hors git)
- **Interprétation** : marge modeste du ResNet-50 sur le RF (+6,4 pts mAP_macro) — attendu sur un sous-ensemble de 20k patchs en RGB seul ; la VRAM réelle (16 Go, correction du cadrage) laisse de la marge pour des batchs plus gros et des modèles plus lourds. Les splits GeoBench-2 ne sont pas les splits officiels reBEN → comparaison interne uniquement, à documenter comme limite dans un manuscrit.
- **Prochaine étape** : EfficientNet-B0 et ViT-S (même protocole), RemoteCLIP zero-shot (plancher à coût nul), puis probes SatMAE/Prithvi ; trancher si le reBEN complet est requis pour les chiffres de publication

---

## 2026-11-15 — Benchmark : 4 méthodes supplémentaires (XGBoost, EfficientNet-B0, ViT-S/16, RemoteCLIP)

- **Objectif** : porter le tableau à ~6 méthodes sur 3 familles (classique, classification, foundation)
- **Config** : même protocole que le 10/11 (GeoBench-2 20k/4k/4k, 19 classes). XGBoost 300 arbres `hist` sur les 27 features spectrales ; EfficientNet-B0 (timm ImageNet, lr 3e-4, batch 128, bf16, early stop epoch 7 / best epoch 1) ; ViT-S/16 (timm, pos-embed interpolée à 120 px, lr 1e-4, best epoch 2) ; RemoteCLIP ViT-B/32 zero-shot — cosinus image↔19 prompts `a satellite image of {classe}`, rescalés [0,1]
- **Résultat brut** (test, mAP_macro / mAP_micro) : XGBoost 0,551/0,761 ; EfficientNet-B0 0,597/0,789 ; **ViT-S/16 0,644/0,807** ; RemoteCLIP zero-shot 0,247/0,254. Coûts : ViT-S 21,6 M params, VRAM 1,5 Go, 9,2 min, 293 img/s ; XGB 56 400 img/s CPU. Lignes dans `benchmark/resultats.csv`, dashboard régénéré.
- **Interprétation** : ViT-S/16 prend la tête (+4,1 pts mAP_macro sur ResNet-50) malgré l'interpolation du pos-embed à 120 px — le pretraining ImageNet transfère bien. XGBoost > RF (+1,2 pt) à coût quasi nul, cohérent avec le tabulaire spectral. Le zero-shot RemoteCLIP est faible : attendu sur classes CLC fines avec prompt simple — le plancher « coût nul » est établi mais la vraie mesure FM sera le linear probe.
- **Prochaine étape** : linear probe RemoteCLIP (features gelées → tête logistique) pour isoler la qualité des features vs le prompt ; probes SatMAE/Prithvi (entrées multispectrales — débloque l'axe « 12 bandes ») ; éventuellement ResNet-50 12 bandes pour mesurer l'apport spectral
