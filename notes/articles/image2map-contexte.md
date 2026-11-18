# Contexte aval : traduction satellite↔carte — pix2pix & CycleGAN

Note de regroupement pour les références du scénario aval « génération de cartes ».

## 1. pix2pix (`isola2017-pix2pix`, CVPR 2017)

GAN conditionnel image→image apprenant des paires alignées ; le dataset de démo inclut littéralement des paires satellite↔carte (Google Maps). C'est le précédent direct : si SatLabel produit des paires (imagerie S2, masques de zones), un pix2pix-like peut apprendre satellite→carte stylisée.

## 2. CycleGAN (`zhu2017-cyclegan`, ICCV 2017)

Traduction non appariée par cycle-consistency — pertinent si on dispose d'images S2 et de cartes sans correspondance exacte (ex. tuiles Mapnik OSM vs S2 : elles sont en fait alignées, donc pix2pix suffirait, mais CycleGAN ouvre le transfert de style entre cartographies).

## 3. Position pour SatLabel

- Le dataset multi-labels qu'on construit (image + masques CLC + masques OSM) est exactement le format d'entrée des traducteurs conditionnels
- Voie moderne à surveiller : diffusion conditioned on semantic maps (ControlNet-style) plutôt que GAN — la littérature 2024+ sur la génération géospatiale conditionnée sera à ajouter à la biblio quand la direction aval sera tranchée (cf. megaplan §6, « on verra ce qu'on trouvera »)
