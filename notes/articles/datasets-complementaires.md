# Datasets complémentaires : WorldCover, DeepGlobe, LoveDA, SEN12MS-CR

Note de regroupement pour les ressources secondaires — détail dans `satlabel.bib`.

## 1. ESA WorldCover 10 m (`zanaga2022-worldcover`)

Produit global d'occupation du sol à 10 m, 11 classes, issu de la fusion Sentinel-1 + Sentinel-2 (Zanaga et al., Zenodo v200). Utile comme **vérité de référence croisée** : où CLC 2018 et WorldCover divergent sur nos tuiles France, le label est suspect — signal exploitable pour cibler la revue human-in-the-loop.

## 2. DeepGlobe 2018 (`demir2018-deepglobe`)

Trois challenges CVPR : extraction de routes, détection de bâtiments, classification d'occupation du sol (7 classes, imagerie ~50 cm). Référence historique montrant qu'**à 50 cm les routes sont extractibles** — contraste direct avec la non-résolubilité à 10 m S2, argument pour notre couche OSM et l'extension haute résolution.

## 3. LoveDA (`wang2021-loveda`)

Dataset de domain adaptive segmentation (~30 cm, Chine urbain/rural, 7 classes). Valeur pour SatLabel : cadre d'évaluation de la **généralisation géographique** — notre dataset France pourra être testé en transfert sur d'autres territoires.

## 4. SEN12MS-CR (`ebel2021-sen12mscr`)

Dataset de cloud removal : paires S1↔S2 nuageux/sans-nuage, fusion SAR-optique pour reconstruire sous les nuages. Pertinent si le composite saisonnier laisse des trous nuageux — alternative au simple masquage SCL pour les zones à forte nébulosité (montagne, littoral ouest).

## 5. Synthèse pour le projet

| Produit | Résolution | Classes | Usage SatLabel |
|---|---|---|---|
| WorldCover | 10 m | 11 | Validation croisée labels CLC |
| DeepGlobe | ~50 cm | 7 | Argument limitation 10 m (routes) |
| LoveDA | ~30 cm | 7 | Cadre test de transfert v2 |
| SEN12MS-CR | 10 m | — | Cloud removal si nécessaire |
