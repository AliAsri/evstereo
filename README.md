# evstereo — détection rapide des objets mobiles par stéréo événementielle

Chaîne de détection et de localisation 3D des objets en mouvement à partir d'une paire de **caméras
événementielles**, conçue pour la **latence minimale** sur un processeur ordinaire (sans GPU).

Un petit U-Net quantifié en INT8 lit les deux caméras et décide de ce qui bouge ; l'appariement stéréo ne mesure la
distance que des objets retenus. Sur le jeu de données de conduite DSEC, la chaîne calcule une étape en 23 ms et réagit en
**35 ms** en moyenne, de jour comme de nuit.

![Chaîne finale sur la séquence de jour 13_a](media/chaine_13_a.webp)

*Chaîne finale sur `zurich_city_13_a` (jour), en mode continu : événements, probabilité « mobile » du U-Net (vert :
vérité DSEC-MOS), disparités StereoBM sur les objets, objets 3D et leur distance.*

![Caméra classique + YOLO11n contre caméra événementielle](media/comparaison_13_a.webp)

*Mêmes instants, même ordinateur : à gauche, l'image couleur à 20 i/s et YOLO11n ; à droite, les événements et les
objets de la chaîne (contour blanc : vérité DSEC-MOS). YOLO11n trouve souvent plus d'objets ; la chaîne réagit plus
vite (environ 12 ms de moins face à une caméra à 20 i/s) et donne la distance.*

## La chaîne

À chaque étape (mode continu : une étape repart dès la fin de la précédente) :

1. **Détecteur** : U-Net de 489 729 paramètres, quantifié en INT8 et exécuté par OpenVINO, sur trois grilles de voxels :
   événements gauches des 50 dernières ms, événements gauches d'il y a 100 ms, événements droits des 50 dernières ms
   (15 canaux, demi-résolution). Il ne lit que les lignes ≥ 120 de l'image et donne une probabilité « mobile » par pixel.
2. **Masque** : pixels actifs (événement dans les 10 dernières ms) de probabilité > 0,3, regroupés par dilatation
   7 × 7 ; un groupe est gardé s'il a au moins 20 pixels et un pic de probabilité ≥ 0,99.
3. **Stéréo** : StereoBM d'OpenCV (bloc 19, 160 disparités) sur des surfaces temporelles de 30 ms, calculées et
   appariées seulement sur les bandes des objets.
4. **Objets 3D** : disparité de chaque objet par le mode de l'histogramme (au moins 5 disparités, plancher 4 px),
   position par triangulation ; les objets à plus de 4 m au-dessus de la caméra sont écartés.

Les calculs coûteux sont compilés avec Numba (rectification, voxels, surfaces temporelles, filtre de confiance).
Tous les réglages sont dans `LearnedConfig` (`src/evstereo/learned.py`). La chaîne finale a été choisie sans le test (validation
et séquences retirées de l'apprentissage), puis figée.

## Résultats

DSEC + masques DSEC-MOS, mode continu, CPU AMD Ryzen 5 PRO 7535U (6 cœurs). Qualité : `outputs/*_2C.json`. Temps de test :
`outputs/temps_2C.json`, médiane de trois passages dans une même session, après un redémarrage.

| | Calcul moy. | Réaction moy. (cas défavorable) | Précision | Rappel | F1 [IC 95 %] |
|---|---|---|---|---|---|
| Validation (`04_e`, fin de `09_b`) | 22,8 ms | 35 (54) ms | 83,5 % | 71,1 % | 76,8 % [71,9 ; 87,3] |
| Test `13_a` (jour) | 22,2 ms | 34 (55) ms | 84,1 % | 60,7 % | 70,5 % |
| Test `09_e` (nuit) | 23,3 ms | 36 (58) ms | 88,8 % | 48,1 % | 62,4 % |
| **Test (total)** | **23,0 ms** | **35 (57) ms** | 87,0 % | 51,9 % | **65,0 % [58,6 ; 70,1]** |
| `13_b`, second test (jour) | 22,7 ms | 35 (57) ms | 83,1 % | 67,4 % | 74,5 % [67,2 ; 83,3] |

- **Calcul** : rectification, détecteur, stéréo et objets (lecture des fichiers exclue). Postes en test : 3,2 /
  10,6 / 8,0 / 1,2 ms (la stéréo compte la construction du masque, environ 3 ms).
- **Réaction** : attente de l'étape suivante plus le calcul, soit environ 1,5 fois le calcul
  (`evaluation.continuous_reaction`), pour un mouvement détecté dès cette étape. Elle est calculée à partir des durées
  mesurées. Cas défavorable : mouvement apparu juste au début d'une étape (95e centile de deux étapes successives).
- **IC 95 %** : bootstrap par blocs d'une seconde, plutôt étroit (avec des blocs de 5 s : [53,4 ; 71,2] en test). Il ne couvre pas
  d'autres lieux.
- **Rappel** : objets annotés ayant au moins 50 pixels actifs ; 14 à 33 % des objets, selon la séquence, n'y comptent pas.

**Position 3D** par rapport à la disparité LiDAR de DSEC (erreur médiane de profondeur des objets mobiles) : 4,2 % de jour
(`04_e`, validation : DSEC ne publie pas de vérité pour `13_a`), 11,1 % de nuit (`09_e`, test). Les objets à moins de 15 m sont
les mieux retrouvés (86 % de jour, 67 % de nuit) et les mieux placés (2,4 et 5,7 % d'erreur). Fichiers :
`outputs/profondeur_2C*.json`.

**Apport de la caméra droite au détecteur** (`outputs/protocole_role_stereo.md`) : sur trois séquences retirées de
l'apprentissage, +2,0 points de F1 par rapport au même réseau à une caméra [0,1 ; 4,1] avec deux graines, pour environ 3 ms de
réaction. Avec trois graines de plus par réseau : +2,7 points [−0,1 ; 5,6]. Le gain, de nuit seulement, **n'est donc pas établi**.

**Par rapport à la version précédente, à une caméra** (`outputs/*_int8.json`) : en test, la précision gagne 12,1 points
[7,4 ; 16,2] ; le F1 gagne 1,4 point, un écart non établi [−3,2 ; 5,0] ; la distance de nuit est moins bonne (8,6 % avant).
Mesurées le même jour, les deux versions réagissent en 35 ms : les 47 ms publiées auparavant venaient d'une session où
l'ordinateur était plus lent.

**Règles qui utilisent la stéréo** (validation, `outputs/ablation/`) : le filtre de hauteur apporte 1,2 point de précision
[0,0 ; 3,3]. La règle des 5 disparités n'écarte plus aucun objet.

**Stéréo sur les bandes** (validation, même masque, `scripts/bench_stereo.py`, `outputs/stereo_bandes_2C.json`) : 6,0 ms
contre 12,4 ms sur l'image entière (6,6 ms avec les bandes mais des surfaces sur toute l'image), pour les mêmes objets à la
même disparité aux 348 instants.

**Moins de cœurs, sur le même processeur** (validation, `outputs/coeurs/*_2C_*`, `evaluate.py --cores N`) : réaction 35 / 38 / 51 / 75 ms
avec 6 / 4 / 2 / 1 cœurs, qualité inchangée. L'INT8 fait passer le détecteur de 15,4 à 9,8 ms, sans perte de F1 mesurable
(+0,4 point [−0,1 ; 1,0]).

**Face à une caméra classique** (`scripts/eval_frames.py`, `outputs/images/`) : sur le même PC, avec un même compte par boîtes
(IoU ≥ 0,5), YOLO11n sur les images couleur à 20 i/s détecte mieux en test (F1 53,3 % contre 37,7 %) mais réagit plus
lentement : 50 ms contre 38 ms dans la même session, soit **environ 12 ms d'écart**. Cette avance vient de l'attente des images,
pas du calcul (25 ms des deux côtés) : avec une caméra plus rapide (simulée, `--cadence`), elle tombe à environ 4 ms à 30 i/s et
disparaît à 1 000 i/s. Avec une entrée de 480 × 640 (validation), YOLO11n égale ou devance la chaîne dès 30 i/s. Il n'est pas
quantifié ici ; sur la validation, l'INT8 lui fait gagner environ 5 ms de réaction. Fichier : `outputs/temps_comparaison.json`.

*Correction du 17/12/2026 :* l'écart publié avant, 22 ms, était trop grand. `eval_frames.py` faisait recopier l'image à YOLO11n
pendant la mesure. Les détections sont inchangées ; les temps contenus dans `outputs/images/` sont ceux d'avant la correction.

**Alerte avant la distance** (mesure complémentaire, la chaîne ne change pas) : les groupes du masque sont prêts avant la stéréo.
En test, cette alerte réagit en 29,6 ms contre 36,2 ms pour la chaîne complète dans la même session. Sur la validation, le F1
passe de 76,8 à 76,3 %.

### Limites connues

- Près d'un tiers des objets qui apparaissent ne sont jamais détectés (42 % de nuit) ; de jour, le rappel baisse pour
  les objets rapides dans l'image. Pour un objet qui apparaît, aucune avance n'est établie, ni sur YOLO11n, ni sur la
  version à une caméra.
- La chaîne signale les pixels actifs des objets, pas leur forme complète (IoU pixel 34,5 %).
- Disparités cherchées de 0 à 159 px : un objet à moins d'environ 2,2 m ne peut pas être placé. Un objet mesuré dans
  les 5 derniers pixels de la plage est signalé (`Object3D.at_limit`, « ≤ » devant sa distance dans les animations) ; un
  objet nettement plus proche peut échapper à ce signal et recevoir une distance fausse.
- De nuit, plus de la moitié des objets annoncés à moins de 15 m sont en réalité plus loin.
- La validation est proche de l'apprentissage ; le test a été consulté plusieurs fois au cours du développement.
- La séquence `13_b` n'a servi à aucun choix, mais elle a été remesurée à chaque version, alors que son protocole
  (`outputs/protocole_test_13_b.md`) prévoyait une seule mesure (F1 64,4 %). Elle vient probablement du même endroit que `13_a`.
- Temps mesurés sur un PC portable non dédié : ils varient d'une session à l'autre ; seuls les écarts mesurés dans une même
  session se comparent.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/evstereo/` | `io_dsec.py` (lecture de DSEC, rectification), `learned.py` (voxels, U-Net, chaîne complète), `stereo.py` (surfaces temporelles, StereoBM sur les bandes), `detection.py` (objets 3D), `evaluation.py` (métriques, réaction, bootstrap, suivi) |
| `scripts/` | `build_mos_dataset.py`, `train_mos_unet.py`, `quantize_int8.py`, `evaluate.py`, `eval_depth_gt.py`, `bench_stereo.py`, `eval_frames.py`, `apparie.py` (écarts appariés), `make_gifs.py`, `make_gif_compare.py` ; outils communs dans `common.py` |
| `tests/` | 44 tests (`pytest`) |
| `outputs/` | Résultats JSON : `*_2C*.json` (chaîne actuelle), `ablation/`, `coeurs/`, `images/` (caméra classique), protocoles écrits avant les mesures ; les autres fichiers sont des mesures des versions précédentes (`*_int8*` : une caméra, INT8) |

## Installation

Python 3.12 :

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Données

Les données sont lues dans le dossier donné par la variable d'environnement `EVSTEREO_DATA`
(par défaut `~/data/evstereo`) :

```
<EVSTEREO_DATA>/<séquence>/events/{left,right}/events.h5
<EVSTEREO_DATA>/<séquence>/events/{left,right}/rectify_map.h5
<EVSTEREO_DATA>/<séquence>/calibration/cam_to_cam.yaml
<EVSTEREO_DATA>/<séquence>/images/timestamps.txt
<EVSTEREO_DATA>/<séquence>/disparity/event/*.png          (vérité LiDAR, si disponible)
<EVSTEREO_DATA>/dsec_mos/DSEC-MOS/gt_mask/<séquence>/*.png  (masques des objets mobiles)
<EVSTEREO_DATA>/rgb/<séquence>/*.png                        (images couleur rectifiées, comparaison seulement)
<EVSTEREO_DATA>/models/                                     (réseaux appris)
```

- **DSEC** (Gehrig et al., 2021, *IEEE RA-L*) : https://dsec.ifi.uzh.ch/
- **DSEC-MOS** (Zhou et al., 2024) : masques d'objets mobiles à 20 Hz (publiés sans licence explicite).
- Découpage : apprentissage sur 12 séquences (dont les 70 % initiaux de `09_b`), validation sur `04_e` et le dernier
  quart de `09_b`, test sur `13_a` (jour) et `09_e` (nuit), puis `13_b`, qui n'a servi à aucun choix.

## Utilisation

**Les réseaux appris ne sont pas fournis** : il faut les réapprendre avec les commandes ci-dessous, et les chiffres obtenus
peuvent donc différer un peu de ceux du tableau.

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m pytest -q tests
# exemples d'apprentissage et de validation : toutes les séquences, masques pairs puis impairs
$seqs = "04_b 04_c 04_d 04_e 04_f 00_a 00_b 01_c 01_d 01_e 14_b 14_c 09_b".Split() | ForEach-Object { "zurich_city_$_" }
& $py scripts\build_mos_dataset.py $seqs --offset 0
& $py scripts\build_mos_dataset.py $seqs --offset 1
# sans option, les scripts suivants créent puis utilisent le modèle final (unet_mos_2C_12seq)
& $py scripts\train_mos_unet.py                                          # apprentissage et réglages sur la validation
& $py scripts\quantize_int8.py                                           # réseau INT8 (étalonnage sur l'apprentissage)
& $py scripts\evaluate.py --split val --out runs\validation.json        # qualité et latence
& $py scripts\evaluate.py --split test --out runs\test.json
& $py scripts\eval_depth_gt.py --out runs\profondeur.json               # précision 3D par rapport au LiDAR
& $py scripts\bench_stereo.py --out runs\stereo_bandes.json             # stéréo : image entière ou bandes
# YOLO11n : `yolo export model=yolo11n.pt format=openvino`, puis placer yolo11n_openvino_model dans <EVSTEREO_DATA>\models
& $py scripts\eval_frames.py --det yolo --split val --out runs\yolo_val.json    # caméra classique
& $py scripts\eval_frames.py --choose runs\yolo_val.json                 # seuils choisis sur la validation
& $py scripts\make_gifs.py --seq zurich_city_13_a --n 80 --out media\chaine_13_a.webp               # animations du README (.webp ou .gif)
& $py scripts\make_gif_compare.py --seq zurich_city_13_a --n 80 --out media\comparaison_13_a.webp
```

Options utiles de `evaluate.py` : `--fp32` (réseau non quantifié), `--cores N` (N cœurs physiques),
`--ablation hauteur|3d` (sans les règles stéréo). `--cores` n'existe que sous Windows.
Les scripts de mesure utilisent le modèle final ; `--model` en indique un autre.
`train_mos_unet.py` et `quantize_int8.py` refusent d'écraser un modèle existant, sauf avec `--force`.

## Licence

Code sous licence MIT (`LICENSE`). Les animations de `media/` sont dérivées de DSEC (Gehrig et al., 2021,
https://dsec.ifi.uzh.ch), modifiées (recadrage, superpositions), et distribuées sous
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) ; la licence MIT ne couvre que le code. Les données DSEC
et DSEC-MOS et les bibliothèques gardent leurs propres licences (ultralytics, utilisé seulement pour la comparaison, est
sous AGPL-3.0).
