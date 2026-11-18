# Mégaplan — Pipeline d'étiquetage d'images satellite (Sentinel-2 + CLC/OSM)

Construire une pipeline de recherche produisant un dataset de zones étiquetées (occupation du sol CORINE + éléments linéaires OSM) à partir d'imagerie Sentinel-2 sur la France, précédée d'un état de l'art avec bibliographie et d'un benchmark de méthodes ML sur BigEarthNet, le tout accompagné de deux skills globaux (copilote recherche + grill_me).

## 1. Contexte et objectif

Projet de recherche (visée : publication) hébergé dans `F:/Pro/ObsidianPro/Recherche/SatLabel/`. L'objectif est une pipeline de traitement d'image satellite produisant des cartes de zones étiquetées (zones urbaines/rurales, agriculture, forêts, routes, fleuves, mers…). La direction applicative finale (dataset pour génération de cartes, traduction satellite→carte, ou fin en soi) reste volontairement ouverte — le dataset est le livrable pivot, conçu pour être réutilisable.

**Décisions validées (session de cadrage) :**

| Question | Décision |
|---|---|
| Imagerie | Sentinel-2 L2A (Copernicus), stockage de toutes les bandes, sous-ensemble variable selon le modèle |
| Taxonomie | CORINE Land Cover (zones) + couches OSM séparées (routes, hydrographie) — multi-label |
| Zone | France métropolitaine |
| Benchmark | Toutes les familles : ML classique, CNN segmentation, foundation models, scene classification |
| Point de départ | Benchmark sur BigEarthNet d'abord, dataset from scratch ensuite |
| Compute | RTX 4060 **Ti 16 Go** locale (corrigé le 2026-11-10 : la machine a 16 Go, pas 8 — vérifié par `nvidia-smi`) + Colab T4 / Kaggle P100 gratuits |
| Bibliographie | Évolutive (~15-20 articles au départ), enrichie par le skill |
| Livrables | Notes Obsidian par article + BibTeX + synthèse + tableur benchmark |
| Temporalité | Composite médian saisonnier (v1), série temporelle (v2) |
| Stack | TorchGeo + PyTorch Lightning ; rasterio/geopandas ; tracking CSV/TensorBoard |
| QC labels | Human-in-the-loop outillé (outil choisi au moment venu) |
| Organisation | Projet dans `Recherche/SatLabel/` (sous-dossier dédié), skills **globaux** dans `%APPDATA%/devin/skills/` |

**Décisions ajoutées (Phase 2, 2026-11-10) :**

| Question | Décision |
|---|---|
| Env Python benchmark | WSL2 Ubuntu 24.04 + venv `~/venvs/satlabel` (Python 3.12, `uv`) — GPU vérifié, GDAL via wheels, cohérent avec Colab ; dépendances figées dans `code/requirements-lock.txt` |
| Sous-ensemble BENv2 | GeoBench-2 `m-bigearthnetv2` (`aialliance/benv2` HF, tortilla 9,1 Go, 28 000 patchs : 20 000 train / 4 000 val / 4 000 test, splits GeoBench-2 propres) — justifié par l'espace disque (84 Go libres sur F:). **Caveat** : splits ≠ splits officiels reBEN → résultats non comparables aux chiffres publiés ; le reBEN complet reste l'option pour les runs de publication (Colab/disque) |

**Contraintes héritées du workspace ObsidianPro :** notes en français accentué, numérotation `X.Y`, citations académiques systématiques, vocabulaire rigoureux (Agent Recherche + Agent Enseignement CV).

---

## 2. Structure du projet

```
ObsidianPro/Recherche/SatLabel/
├── README.md                    # Point d'entrée du projet
├── megaplan.md                  # Ce plan, versionné avec le projet
├── biblio/
│   └── satlabel.bib             # BibTeX évolutif
├── notes/
│   ├── articles/                # Une note par article (template fixe)
│   └── synthese-etat-de-l-art.md
├── benchmark/
│   ├── resultats.csv            # Tableur consolidé : méthode/dataset/métriques/coûts
│   ├── configs/                 # Configs Lightning par expérience
│   └── notebooks/               # Notebooks Colab/Kaggle exportés
├── code/
│   ├── pyproject.toml           # Projet Python (torchgeo, lightning, rasterio, geopandas…)
│   ├── src/satlabel/
│   │   ├── acquisition/         # STAC/Copernicus Data Space, composite S2
│   │   ├── labels/              # Rasterisation CLC + OSM
│   │   ├── tiling/              # Découpage, splits spatiaux
│   │   ├── models/              # Wrappers benchmark (classique, CNN, FM)
│   │   └── eval/                # Métriques + logging
│   └── scripts/                 # CLI : download, build-dataset, train, eval
├── notebooks/                   # Exploration, visualisation QC
└── data/                        # À ajouter au .gitignore du vault
    ├── raw/                     # S2 L2A, CLC, OSM extracts
    └── tiles/                   # Tuiles + masques + metadata
```

Le vault ObsidianPro est sous git : ajouter `Recherche/SatLabel/data/` au `.gitignore`.

---

## 3. Phase 1 — État de l'art et bibliographie (premier livrable)

### 3.1 Bibliographie initiale (~20-25 articles, premier jet)

**Surveys :**
- Zhu et al. 2017 — *Deep Learning in Remote Sensing: A Comprehensive Review and List of Resources* (IEEE GRSM)
- Yuan et al. 2020 — *Deep learning in environmental remote sensing: Achievements and challenges* (Remote Sensing of Environment)
- Li et al. 2024 — *Foundation Models for Remote Sensing and Earth Observation: A Survey* (arXiv:2410.16602)
- *Vision Foundation Models in Remote Sensing: A Survey* (arXiv:2408.03464)
- *A Genealogy of Foundation Models in Remote Sensing* (arXiv:2504.17177)

**Datasets :**
- Sumbul et al. 2019 — *BigEarthNet: A Large-Scale Benchmark Archive* (IGARSS)
- Clasen et al. 2025 — *BigEarthNet v2.0* (labels CLC hiérarchiques, splits géospatiaux)
- Schmitt et al. 2019 — *SEN12MS* (S1+S2+MODIS land cover)
- Helber et al. 2019 — *EuroSAT* (classification de scènes S2, 10 classes)
- Brown et al. 2022 — *Dynamic World* (LULC 9 classes quasi temps réel, Nature Sci. Data)
- Zanaga et al. — *ESA WorldCover 10m* (S1+S2)
- Bossard et al. 2000 + docs CLC2018 — méthodologie CORINE Land Cover
- Kaiser et al. 2017 — *Learning Aerial Image Segmentation from Online Maps* (OSM comme source de labels — central pour notre approche)
- Garioud et al. — *FLAIR* (IGN, aérien France — extension haute résolution)

**Méthodes classiques et CNN :**
- Ronneberger et al. 2015 — *U-Net*
- Chen et al. 2018 — *DeepLabV3+*
- Xie et al. 2021 — *SegFormer*
- Papoutsis et al. 2022 — *Benchmarking and scaling of deep learning models for land cover image classification* (ISPRS J. — zoo de 62 modèles sur BigEarthNet, référence clé pour nos métriques)

**Foundation models / SSL :**
- Mañas et al. 2021 — *Seasonal Contrast (SeCo)*
- Cong et al. 2022 — *SatMAE*
- Reed et al. — *Scale-MAE*
- Jakubik et al. 2023 — *Prithvi* (IBM/NASA)
- Liu et al. 2023 — *RemoteCLIP*
- Fuller et al. — *CROMA* ; Guo et al. — *SkySense* ; Clay ; TerraMind (2025) ; GeoSAM/RSPrompter (adaptations SAM)

**Génération de cartes (contexte aval) :**
- Isola et al. 2017 — *pix2pix* (précédent satellite↔carte) ; Zhu et al. 2017 — *CycleGAN*

### 3.2 Livrables de la phase

- `biblio/satlabel.bib` — entrées BibTeX propres (champs complets : doi, url, année)
- `notes/articles/<auteur><année>-<mot-clé>.md` — template : Résumé / Méthode / Données / Métriques / Limites / Pertinence pour SatLabel
- `notes/synthese-etat-de-l-art.md` — synthèse comparative : taxonomies d'occupation du sol, stratégies de labels faibles (CLC/OSM), modèles par famille, métriques standard
- `benchmark/methodes-candidates.csv` — première liste des méthodes à benchmarker avec justification

### 3.3 Critères d'acceptation

- Chaque note article citée dans la synthèse et présente dans le .bib
- La synthèse tranche : taxonomie CLC niveau 2 vs 3, taille de tuile cible, métriques de référence
- Revue ensemble avant de lancer la phase 2

---

## 4. Phase 2 — Benchmark des méthodes sur BigEarthNet

**Support :** BigEarthNet v2.0 (549 488 patchs S2 12 bandes 120×120 px + labels multi-label CLC 19 classes + cartes de référence pixel-level). Le volume total est ~59 Gio → sous-échantillonnage via GeoBench-2 `m-bigearthnetv2` (28 000 patchs : 20 000/4 000/4 000, splits propres à GeoBench-2 — voir table des décisions §1).

**Familles comparées :**
1. **Classique** : Random Forest / XGBoost sur features spectrales + indices (NDVI, NDWI, NDBI) — baseline coût minimal
2. **Scene classification multi-label** : ResNet-50, EfficientNet, ViT-small — métriques mAP, F1/F2 micro-macro (convention BigEarthNet)
3. **Segmentation pixel-level** : U-Net, DeepLabV3+, SegFormer (sur les cartes de référence de BigEarthNet v2 ou transfer vers nos tuiles) — métriques mIoU, per-class IoU
4. **Foundation models** : RemoteCLIP (zero-shot), SatMAE / Prithvi / CROMA (linear probe puis fine-tune partiel) — comparaison qualité/coût vs entraînement from scratch

**Coûts mesurés (toutes méthodes)** : temps d'entraînement, temps inférence/tuile, VRAM pic, nb de paramètres, heures prépa données. Consolidation dans `benchmark/resultats.csv` (colonnes : méthode, famille, dataset, mAP/F1/mIoU, params, VRAM, tps train, tps inf, env).

**Environnement :** deux setups documentés — local **WSL2 Ubuntu** (4060 Ti 16 Go, AMP bf16 ; venv `~/venvs/satlabel`, procédure dans `README.md` §5) et notebook Colab/Kaggle exporté dans `benchmark/notebooks/`.

**Risque connu :** installation rasterio/GDAL sous Windows → résolu par WSL2 (décision consignée §1) ; garder conda/mamba en fallback documenté dans le README.

---

## 5. Phase 3 — Pipeline dataset France (from scratch)

1. **Acquisition** : `pystac-client` sur Copernicus Data Space STAC — sélection des tuiles S2 couvrant la France, filtrage nuages (bande SCL), composite médian par saison.
2. **Labels zones** : téléchargement CLC 2018 (Copernicus Land Monitoring Service), rasterisation du vecteur à 10 m alignée sur la grille S2 (CRS UTM des tuiles).
3. **Labels linéaires** : extract OSM France (Geofabrik) → filtrage `highway`, `waterway`, `railway`, `natural=water/coastline` → rasterisation en masques séparés (canaux multi-labels).
4. **Tiling** : tuiles 256×256 px (2,56 km) ou 512, stride configurable ; split train/val/test **spatial** (par tuile S2 ou blocs de grille) pour éviter le leakage.
5. **Stockage** : GeoTIFF par tuile + masques + fichier metadata (parquet/jsonl) + datasheet dataset.
6. **Zone pilote** : 1-2 tuiles S2 d'abord (ex. Pays de la Loire — urbain/agri/côte/Loire) pour valider la chaîne de bout en bout avant montée en échelle.

---

## 6. Phase 4 — QC human-in-the-loop + dataset v1

- Revue visuelle d'un échantillon stratifié de tuiles (par classe CLC et densité de labels)
- Choix de l'outil HITL **à décider au premier batch** (QGIS / Label Studio / outil maison — cf. session de cadrage)
- Métriques de cohérence : accord CLC vs modèle benchmark, taux de pixels sans label, confusion inter-classes
- Publication interne : datasheet + carte de couverture + stats par classe

**Extensions v2 (hors scope initial) :** série temporelle S2, pseudo-labellisation itérative, fusion Sentinel-1 SAR, imagerie haute rés (IGN BD Ortho / FLAIR) pour valider le transfert, downstream génération de cartes.

---

## 7. Skills globaux à créer (`%APPDATA%/devin/skills/`)

### 7.1 `sat-research` — copilote de recherche
Contenu : contexte complet du projet (ce mégaplan, décisions de cadrage, taxonomie CLC+OSM, stack, contraintes ObsidianPro : français accentué, numérotation X.Y, citations). Workflows :
- chargement de contexte en début de session (`/sat-research`)
- **add-paper** : fetch article → génère note Obsidian template + entrée .bib
- **benchmark-log** : ajoute une ligne normalisée dans `resultats.csv`
- **journal** : entrée datée dans le journal d'expériences
Frontmatter : `triggers: [user, model]`, `allowed-tools: read, write, exec, web_search, webfetch`.

### 7.2 `grill-me` — cadrage par interrogation
Skill générique : poser des questions structurées par salves (ask_user_question) jusqu'à épuisement, puis produire un mégaplan documenté. Réutilisable pour tout futur projet.

---

## 8. Ordre d'exécution de l'implémentation

1. Créer la structure `Recherche/SatLabel/` + README + megaplan + .gitignore data
2. Créer les deux skills globaux (immédiatement utiles pour la suite)
3. Phase 1 : produire la bibliographie initiale (.bib + ~20 notes + synthèse + tableur méthodes) — **premier livrable**
4. Phase 2 : setup env Python + sous-ensemble BigEarthNet + benchmark baselines → `resultats.csv`
5. Phase 3 : pipeline acquisition sur zone pilote → premières tuiles QC
6. Phase 4 : choix outil HITL + revue + dataset v1

## 9. Vérification

- [ ] `satlabel.bib` valide (parsing bibtex), chaque note liée
- [ ] Synthèse relue et validée ensemble avant phase 2
- [x] Un run benchmark complet (baseline RF + ResNet-50) reproductible sur 4060 Ti avec temps/VRAM loggés (2026-11-10, voir `resultats.csv` et journal)
- [ ] Pipeline pilote : ≥1 tuile S2 France avec masques CLC+OSM alignés, revue visuelle OK
- [ ] `/sat-research` et `/grill-me` invoquables dans une nouvelle session

## 10. Risques et considérations

- **Volume** : BigEarthNet ~59 Gio → sous-échantillonnage obligatoire ; stockage data/ hors git
- **VRAM 8 Go** : batch size réduit, mixed precision, tuiles ≤256 px ; prévoir fallback Colab pour fine-tuning ViT-L
- **Précision CLC** : MMU 25 ha et millésime 2018 → bruit de label attendu ; le HITL et la cohérence temporelle S2 (année alignée sur CLC2018) le mitigent
- **Alignement CRS** : S2 (UTM), CLC (ETRS89-LAEA), OSM (WGS84) → reprojection rigoureuse rasterio/geopandas, tests sur la zone pilote
- **Windows/GDAL** : préférer conda/mamba ou WSL2
- **Licences** : Copernicus (libre attribution), OSM ODbL (attribution à documenter dans la datasheet)
