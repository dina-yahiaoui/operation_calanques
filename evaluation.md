# Évaluation — Opération Calanques

Ce document rassemble les données, le protocole d'évaluation, la baseline, puis (palier 2) le tableau des essais et l'analyse des erreurs.

---

## Palier 1 — Données et protocole

### 1. Les données : TACO

- Source : dépôt TACO (`pedropro/TACO`), annotations au format COCO, images téléchargées avec `download.py`.
- Date du téléchargement : …
- Commit du dépôt TACO : …
- Images récupérées : 1 500 / 1 500

| | Valeur |
|---|---|
| Images | 1 500 |
| Annotations (boîtes) | 4 784 |
| Catégories | 60 (dont 1 sans aucune annotation : *Plastified paper bag*) |
| Super-catégories | 28 |
| Objets par image | 3,2 en moyenne, médiane 2, maximum 90 |

Graphiques : `figures/distribution_categories.png`, `figures/distribution_supercategories.png`, `figures/taille_objets.png`, `figures/objets_par_image.png`, `figures/20_images_boites.png`, `figures/images_difficiles.png`.

### 2. Ce que ces données ont de difficile

1. **Peu d'images** : 1 500 images, contre plus de 100 000 pour COCO.
2. **Classes très déséquilibrées** : les 10 catégories les plus fréquentes font 67 % des annotations ; 36 catégories sur 59 ont moins de 50 exemples.
3. **Objets petits** : 67 % des boîtes occupent moins de 1 % de l'image. Les plus petits sont les mégots, le verre cassé et les languettes de canettes.
4. **Scènes inégales** : la moitié des images contient 1 ou 2 objets, mais certaines en contiennent des dizaines (jusqu'à 90).
5. **Pièges techniques** : la rotation EXIF des photos de téléphone décale les boîtes si on ne la corrige pas (`ImageOps.exif_transpose`) ; 517 annotations sont « Unlabeled litter », donc sans vraie catégorie.

### 3. Regroupement en 8 classes

| Classe | Super-catégories TACO | Annotations |
|---|---|---|
| plastique_souple | Plastic bag & wrapper | 850 |
| megot | Cigarette | 667 |
| bouteille | Bottle | 439 |
| carton_papier | Carton, Paper, Paper bag | 426 |
| canette | Can, Pop tab | 372 |
| capsule | Bottle cap | 289 |
| verre_casse | Broken glass | 138 |
| autre | toutes les autres (dont Unlabeled litter) | 1 603 |

**Justification** : l'association veut savoir quels sacs, quels gants et combien de bénévoles prévoir. Les classes suivent le tri par matière (plastique, carton/papier, métal) et isolent les deux cas qui changent le matériel :
- le **verre cassé**, rare mais dangereux : gants épais obligatoires ;
- les **mégots**, très fréquents mais minuscules : il faut des pinces.

Chaque classe a plus de 100 exemples ; les catégories trop rares pour être apprises seules vont dans « autre ».

**Limite assumée** : « autre » est la plus grosse classe (un tiers des annotations). Le choix du regroupement sera testé au palier 2.

### 4. Découpage train / validation / test

- **70 / 15 / 15, par image** (et non par annotation), pour qu'aucun objet d'une même photo ne se retrouve dans deux ensembles.
- **Stratifié** : chaque image reçoit comme strate sa classe la plus rare, puis chaque strate est découpée en 70 / 15 / 15. Sans cela, le verre cassé (présent sur seulement 15 images, dont 4 en contiennent la quasi-totalité) disparaissait presque de la validation.
- Graine fixée : 42. Listes sauvegardées dans `splits/` (`train_ids.txt`, `val_ids.txt`, `test_ids.txt`), plus `classes.json` et les annotations par ensemble au format COCO.

| | Images | Annotations |
|---|---|---|
| Entraînement | 1 052 | 3 380 |
| Validation | 224 | 774 |
| Test | 224 | 630 |

| Classe | train | validation | test |
|---|---|---|---|
| plastique_souple | 607 | 120 | 123 |
| megot | 442 | 132 | 93 |
| bouteille | 311 | 74 | 54 |
| carton_papier | 291 | 66 | 69 |
| canette | 275 | 54 | 43 |
| capsule | 206 | 45 | 38 |
| verre_casse | 120 | 2 | 16 |
| autre | 1 128 | 281 | 194 |

Vérifications : aucune image dans deux ensembles, aucune image perdue, chaque classe présente en validation et en test.

**Limite** : le verre cassé n'a que 2 annotations en validation. Sa mesure en validation n'est pas fiable, et on ne pourra pas régler le modèle sur cette classe.

### 5. La mesure

- **IoU** codée à la main (`notebooks/03_mesure_baseline.ipynb`) et testée sur 6 cas : boîtes identiques (1), disjointes (0), bord commun (0), demi-recouvrement (1/3), boîte incluse (0,25), symétrie.
- **Conversion des formats** : COCO `[x, y, largeur, hauteur]` → torchvision `[x1, y1, x2, y2]`. Oublier la conversion donne une IoU fausse sans aucun message d'erreur (exemple dans le notebook : 0 au lieu de 1).
- **mAP et rappel** avec `COCOeval` (pycocotools), sur la **validation uniquement**.
- **Contrôle de l'évaluation** : en donnant les vraies boîtes comme détections, on obtient bien mAP = 1.
- **Indicateur principal** : mAP@0.5. On suit aussi mAP@[0.5:0.95], le rappel (AR@100), l'AP par classe et par taille d'objet.

### 6. Baseline (validation, 224 images)

| | Vraies boîtes (contrôle) | Hasard | COCO tel quel, avec classes | COCO tel quel, sans classes |
|---|---|---|---|---|
| mAP@0.5 | 1,000 | 0,000 | 0,008 | 0,099 |
| mAP@[0.5:0.95] | 1,000 | 0,000 | 0,006 | 0,051 |
| Rappel (AR@100) | 1,000 | 0,001 | 0,013 | 0,157 |
| mAP petits objets | 1,000 | 0,000 | 0,000 | 0,000 |
| mAP objets moyens | 1,000 | 0,000 | 0,000 | 0,000 |
| mAP grands objets | 1,000 | 0,000 | 0,008 | 0,091 |
| AP@0.5 bouteille | 1,000 | 0,000 | 0,066 | — |
| AP@0.5 autres classes | 1,000 | 0,000 | 0,000 | — |

- **Hasard** : 10 boîtes aléatoires par image, classe tirée selon la fréquence du train.
- **COCO tel quel** : `fasterrcnn_mobilenet_v3_large_320_fpn` pré-entraîné sur COCO, sans aucun entraînement sur TACO. Avec les classes, seule « bottle » est traduite en `bouteille`. Sans les classes (`useCats = 0`), toutes ses détections comptent comme « un objet ».
- Temps de prédiction sur CPU : … s par image.

**Ce que la baseline nous apprend :**

1. **Le hasard ne trouve rien** (mAP@0.5 = 0) : c'est le plancher. Avec des objets aussi petits, une boîte tirée au hasard ne recouvre presque jamais un déchet.
2. **Le modèle COCO ne sait pas nommer nos déchets** (mAP@0.5 = 0,008) : il ne connaît qu'une de nos 8 classes, la bouteille, et même là il est faible (AP = 0,066).
3. **Il sait un peu localiser des objets** : sans les classes, la mAP@0.5 monte à 0,099 et il retrouve environ 16 % des déchets. Ce qu'il a appris sur COCO (formes, contours) sert donc déjà. C'est ce qui justifie le fine-tuning du palier 2 : garder ce savoir et ne remplacer que la dernière couche pour prédire nos 8 classes.
4. **Il est aveugle aux petits et moyens objets** (mAP = 0) : il ne détecte que les grands objets. Or 67 % de nos boîtes occupent moins de 1 % de l'image. La résolution d'entrée du modèle (320 px) est une piste à tester au palier 2.
5. Classes COCO qu'il détecte le plus sur nos photos : … (à compléter avec la sortie du notebook).

**Objectif du palier 2** : dépasser nettement 0,099 de mAP@0.5 sur la validation, et obtenir une AP non nulle sur les petits objets, en particulier les mégots.

*Le jeu de test n'a pas été ouvert pendant le palier 1.*

---

## Palier 2 — Entraînement

*(à venir : tableau des essais, comparaison avec la baseline, analyse des 20 pires erreurs, résultat unique sur le test)*
