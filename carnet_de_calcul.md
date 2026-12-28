# Carnet de calcul — Opération Calanques

## Cadre commun à tous les essais

- **Modèle** : `fasterrcnn_mobilenet_v3_large_320_fpn` (torchvision), pré-entraîné sur COCO, dernière couche remplacée pour 8 classes + le fond.
- **Données** : découpage figé du palier 1 (`splits/`), 1 052 images d'entraînement, 224 de validation. Images tournées selon l'EXIF et réduites à 1 024 px de côté avant l'entraînement.
- **Évaluation** : sur la **validation uniquement**, avec `COCOeval`, à chaque époque. On retient la meilleure époque selon la mAP@0.5. Le test n'est pas ouvert.
- **Réglages fixes** : 10 époques, batch 8, SGD (lr 0,01, momentum 0,9, weight decay 1e-4), planification cosinus, graine 42.
- **Matériel** : Kaggle, GPU Tesla T4 (gratuit). Notebook : `notebooks/04_entrainement_kaggle.ipynb`.
- **Règle** : un seul changement entre deux essais comparés.

---

## Tableau des essais

| Date | Essai | Ce qui change | Matériel | Durée | Entrée | Backbone | Augm. | mAP@0.5 | mAP@[.5:.95] | Rappel | Meilleure époque |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 27/12/2026 | Baseline | Modèle COCO tel quel, sans entraînement | CPU | — | 320 | — | — | 0,008 | 0,006 | 0,013 | — |
| 27/12/2026 | essai_01_reference | Point de départ | Tesla T4 | 5,2 min | 320 | entraîné | non | 0,103 | 0,056 | 0,135 | 7 |
| 28/12/2026 | essai_02_entree_640 | Résolution 320 → **640** (vs essai 1) | Tesla T4 | 7,8 min | **640** | entraîné | non | 0,186 | 0,108 | 0,212 | 7 |
| 28/12/2026 | essai_03_augmentation | Augmentation **activée** (vs essai 2) | Tesla T4 | 8,2 min | 640 | entraîné | **oui** | **0,192** | **0,114** | **0,219** | 10 |
| 28/12/2026 | essai_04_backbone_fige | Backbone **figé** (vs essai 3) | Tesla T4 | 8,2 min | 640 | **figé** | oui | 0,150 | 0,090 | 0,204 | 10 |

Augmentation = retournement horizontal (1 chance sur 2) + luminosité aléatoire (× 0,7 à 1,3).

---

## Détail par classe (AP@0.5 sur la validation, meilleure époque)

| Classe | Essai 1 (320) | Essai 2 (640) | Essai 3 (640 + augm.) | Essai 4 (backbone figé) |
|---|---|---|---|---|
| plastique_souple | 0,207 | 0,338 | 0,333 | 0,238 |
| megot | 0,000 | 0,000 | 0,000 | 0,000 |
| bouteille | 0,141 | 0,354 | 0,397 | 0,238 |
| carton_papier | 0,182 | 0,249 | 0,263 | 0,253 |
| canette | 0,156 | 0,268 | 0,242 | 0,224 |
| capsule | 0,051 | 0,115 | 0,131 | 0,105 |
| verre_casse | 0,000 | 0,000 | 0,000 | 0,000 |
| autre | 0,092 | 0,166 | 0,168 | 0,140 |
| **mAP petits objets** | 0,000 | 0,000 | 0,000 | 0,000 |
| **mAP objets moyens** | 0,000 | 0,023 | 0,027 | 0,008 |
| **mAP grands objets** | 0,091 | 0,186 | 0,198 | 0,158 |

---

## Remarques essai par essai

**Essai 1 — référence (320 px)**
Le modèle apprend nos classes : 0,103 de mAP@0.5 contre 0,008 pour le modèle COCO tel quel. Mais il est aveugle aux mégots, au verre cassé et à tous les petits et moyens objets. La perte de validation remonte dès l'époque 4 alors que celle d'entraînement continue de baisser : sur-apprentissage.
*Hypothèse :* à 320 px, un objet qui occupe 1 % de la photo ne fait plus que 3 × 3 pixels environ.

**Essai 2 — entrée 640 px**
La mAP@0.5 presque doublée (0,103 → 0,186) pour 50 % de temps en plus (5,2 → 7,8 min). Toutes les classes progressent, surtout les bouteilles (0,14 → 0,35). Les objets moyens commencent à être détectés (0,023). Les mégots et le verre cassé restent à 0. Le sur-apprentissage est toujours là.
*Conclusion :* la résolution est le réglage le plus rentable.

**Essai 3 — augmentation de données**
Gain très faible (0,186 → 0,192), trop petit pour être sûr qu'il ne vient pas du hasard (un seul entraînement par réglage). En revanche, la perte de validation remonte moins (0,43 au lieu de 0,49 à la fin) et la mAP monte encore à l'époque 10 : le sur-apprentissage est un peu réduit, et plus d'époques pourraient aider.

**Essai 4 — backbone figé**
Perte de précision (0,192 → 0,150) **sans aucun gain de temps** : 8,2 min au total dans les deux cas, et même la partie entraînement d'une époque ne raccourcit pas (38,8 s contre 37,8 s). Le temps n'est donc pas pris par l'apprentissage du backbone, mais par la lecture et la préparation des images (chargement, décodage, augmentation). La perte la plus forte est sur les bouteilles (0,397 → 0,238). Plus de sur-apprentissage (perte de validation stable), mais le modèle s'adapte moins bien à nos déchets.
*Conclusion :* on garde le backbone entraîné.

---

## Bilan

- **Modèle retenu : essai 3** (640 px, backbone entraîné, augmentation), mAP@0.5 = 0,192 sur la validation, soit environ 2 fois la baseline « sans classes » (0,099) et 24 fois la baseline avec nos classes (0,008).
- **Ce qui a le plus compté** : la résolution d'entrée. **Ce qui n'a pas aidé** : figer le backbone.
- **Coût total** : environ 30 minutes de GPU pour les 4 essais, sur 30 heures de quota hebdomadaire Kaggle.
- **Limite principale** : les mégots (catégorie la plus fréquente) et le verre cassé restent à 0, ainsi que tous les petits objets.
- **Pistes** : résolution plus haute (800–1 024 px), plus d'époques avec augmentation, régler le seuil de confiance sur la validation (jour 10).