# evstereo — détection rapide des objets mobiles par stéréo événementielle

Chaîne de détection et de localisation 3D des objets en mouvement à partir d'une paire de **caméras
événementielles**, conçue pour la **latence minimale** sur un processeur ordinaire (sans GPU).

Une seule caméra décide de ce qui bouge (petit U-Net quantifié en INT8) ; la stéréo ne mesure la distance que des
objets retenus. Sur le jeu de données de conduite DSEC, la chaîne réagit en **47 ms** en moyenne (31 ms de calcul ;
50 ms dans une autre session), de jour comme de nuit.

![Chaîne finale sur la séquence de jour 13_a](media/chaine_13_a.webp)

*Chaîne finale sur `zurich_city_13_a` (jour), en mode continu : événements, probabilité « mobile » du U-Net (vert :
vérité DSEC-MOS), disparités StereoBM sur les objets, objets 3D et leur distance.*

![Caméra classique + YOLO11n contre caméra événementielle](media/comparaison_13_a.webp)

*Mêmes instants, même ordinateur : à gauche, l'image couleur à 20 i/s et YOLO11n ; à droite, les événements et les
objets de la chaîne (contour blanc : vérité DSEC-MOS). YOLO11n trouve souvent plus d'objets ; la chaîne réagit plus
vite (environ 20 ms de moins) et donne la distance.*

## La chaîne

À chaque étape (mode continu : une étape repart dès la fin de la précédente) :

1. **Détecteur** : U-Net de 489 009 paramètres, quantifié en INT8 et exécuté par OpenVINO, sur deux grilles de voxels
   des événements gauches (les 50 dernières ms et celle d'il y a 100 ms ; 10 canaux, demi-résolution). Il ne lit que
   les lignes ≥ 120 de l'image et donne une probabilité « mobile » par pixel.
2. **Masque** : pixels actifs (événement dans les 10 dernières ms) de probabilité > 0,3, regroupés par dilatation
   7 × 7 ; un groupe est gardé s'il a au moins 20 pixels et un pic de probabilité ≥ 0,95.
3. **Stéréo** : StereoBM d'OpenCV (bloc 19, 80 disparités) sur des surfaces temporelles de 30 ms, calculées et
   appariées seulement sur les bandes des objets.
4. **Objets 3D** : disparité de chaque objet par le mode de l'histogramme (au moins 5 disparités, plancher 4 px),
   position par triangulation ; les objets à plus de 4 m au-dessus de la caméra sont écartés.

Les calculs coûteux sont compilés avec Numba (rectification, voxels, surfaces temporelles, filtre de confiance).
Tous les réglages sont dans `LearnedConfig` (`src/evstereo/learned.py`) et ont été choisis sur la validation.

## Résultats

DSEC + masques DSEC-MOS, mode continu, CPU AMD Ryzen 5 PRO 7535U (6 cœurs). Fichiers : `outputs/*_int8.json`.

Ces fichiers sont la **mesure de référence** (la session la plus propre), faite avant le calcul des surfaces
temporelles sur les seules bandes. La chaîne actuelle donne **exactement les mêmes détections**
(`outputs/*_int8_bandes.json`) ; mesurée en entier dans une autre session, où le détecteur, inchangé, était 3 ms plus
lent, elle a donné en test 32,6 ms de calcul et 50 ms de réaction. Les temps varient de quelques ms d'une session à
l'autre ; le gain propre des bandes est mesuré à part (ci-dessous).

| | Calcul moy. | Réaction moy. (cas défavorable) | Précision | Rappel | F1 [IC 95 %] |
|---|---|---|---|---|---|
| Validation (`04_e`, fin de `09_b`) | 29,3 ms | 45 (69) ms | 77,0 % | 66,5 % | 71,3 % |
| Test `13_a` (jour) | 29,3 ms | 45 (74) ms | 70,2 % | 60,4 % | 64,9 % |
| Test `09_e` (nuit) | 31,6 ms | 48 (78) ms | 77,6 % | 53,2 % | 63,1 % |
| **Test (total)** | **30,9 ms** | **47 (76) ms** | 74,8 % | 55,3 % | **63,6 % [58,8 ; 68,2]** |
| `13_b`, gardée de côté (jour) | 31,4 ms | 49 (81) ms | 62,8 % | 67,4 % | 65,1 % [55,7 ; 75,0] |

- **Calcul** : rectification, détecteur, stéréo et objets (lecture des fichiers exclue). Postes en test : 3–4 /
  12 / 13 / 1,6 ms (la stéréo compte la construction du masque, environ 3 ms).
- **Réaction** : attente de l'étape suivante plus le calcul, soit environ 1,5 fois le calcul
  (`evaluation.continuous_reaction`), pour un mouvement détecté dès cette étape. Elle est calculée à partir des durées
  mesurées. Cas défavorable : mouvement apparu juste au début d'une étape (95e centile de deux étapes successives).
- **IC 95 %** : bootstrap par blocs d'une seconde.

**Position 3D** par rapport à la disparité LiDAR de DSEC (erreur médiane de profondeur des objets mobiles) : 4,1 % de jour
(`04_e`, validation : DSEC ne publie pas de vérité pour `13_a`), 8,6 % de nuit (`09_e`, test). Fichier : `outputs/profondeur_int8.json`.

**Apport de la stéréo à la détection** (validation, `outputs/ablation/`) : le filtre de hauteur, qui utilise
la distance mesurée, apporte 1,8 point de précision [0,0 ; 4,3]. Avec la règle des 5 disparités, la précision passe en
tout de 71,5 à 77,0 % (+5,5 points [2,1 ; 9,1]), mais cette règle n'écarte que des objets du bord gauche de l'image, où
StereoBM ne mesure rien (voir les limites).

**Stéréo sur les bandes** (validation, même masque, `scripts/bench_stereo.py`, `outputs/stereo_bandes.json`) : 5,8 ms
contre 9,8 ms sur l'image entière (6,9 ms avec les bandes mais des surfaces sur toute l'image), avec les mêmes
disparités valides aux 351 instants ; seules diffèrent les valeurs négatives, « inconnues », que StereoBM rend là où il
ne mesure rien.

**Processeur plus modeste** (validation, `outputs/coeurs/`, `evaluate.py --cores N`) : réaction 40 / 47 / 63 / 93 ms
avec 6 / 4 / 2 / 1 cœurs, qualité inchangée. L'INT8 fait passer le détecteur de 17,1 à 11,1 ms pour −0,5 point de F1.

**Face à une caméra classique** (`scripts/eval_frames.py`, `outputs/images/`) : sur le même PC, avec un même compte
par boîtes (IoU ≥ 0,5), YOLO11n sur les images couleur à 20 i/s détecte mieux en test (F1 53,3 % contre 31,2 % ;
égalité sur la validation, 32,1 contre 33,1 %) mais réagit plus lentement : 68 ms contre 41 ms dans la même session. Le
temps de YOLO11n en test comprend un filtre de mouvement finalement écarté : c'est une borne haute. Mesuré sans ce filtre
sur la validation, dans une même session, YOLO11n réagit en 59 ms (54 ms quantifié en INT8) et la chaîne en 36 à 41 ms,
soit **environ 20 ms d'écart**. Même à 1 000 i/s simulées (`--cadence`, `outputs/images/cadence.json`), YOLO11n reste à
63 ms en test, limité par son calcul.

### Limites connues

- Un tiers des objets qui apparaissent ne sont jamais détectés (près de la moitié de nuit) ; le rappel baisse pour
  les objets rapides dans l'image.
- La chaîne signale les pixels actifs des objets, pas leur forme complète (IoU pixel 29,9 %).
- Disparités cherchées de 0 à 79 px : un objet à moins d'environ 4,4 m ne peut pas être placé. Un objet mesuré dans
  les 5 derniers pixels de la plage est signalé (`Object3D.at_limit`, « ≤ » devant sa distance dans les animations) ; un
  objet nettement plus proche peut échapper à ce signal et recevoir une distance fausse.
- Bord gauche : StereoBM ne mesure rien sur les 88 premières colonnes (14 % de la largeur). Un objet entièrement dans
  cette bande est perdu.
- La validation est proche de l'apprentissage ; le test a été consulté plusieurs fois au cours du développement, d'où
  la séquence `13_b`, gardée de côté et mesurée selon un protocole écrit d'avance (`outputs/protocole_test_13_b.md`).
- Temps mesurés sur un PC portable non dédié : ils varient de quelques ms d'une session à l'autre.

## Organisation

| Dossier | Contenu |
|---|---|
| `src/evstereo/` | `io_dsec.py` (lecture de DSEC, rectification), `learned.py` (voxels, U-Net, chaîne complète), `stereo.py` (surfaces temporelles, StereoBM sur les bandes), `detection.py` (objets 3D), `evaluation.py` (métriques, réaction, bootstrap, suivi) |
| `scripts/` | `build_mos_dataset.py`, `train_mos_unet.py`, `quantize_int8.py`, `evaluate.py`, `eval_depth_gt.py`, `bench_stereo.py`, `eval_frames.py`, `apparie.py` (écarts de l'ablation), `make_gifs.py`, `make_gif_compare.py` ; outils communs dans `common.py` |
| `tests/` | 43 tests (`pytest`) |
| `outputs/` | Résultats JSON : `*_int8.json` (mesure de référence), `*_int8_bandes.json` (chaîne actuelle, mêmes détections), `stereo_bandes.json`, `ablation/`, `coeurs/`, `images/` (caméra classique) ; les autres fichiers sont des mesures antérieures (réseau FP32) |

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
  quart de `09_b`, test sur `13_a` (jour) et `09_e` (nuit), puis `13_b`, gardée de côté.

## Utilisation

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m pytest -q tests
& $py scripts\build_mos_dataset.py zurich_city_04_c --offset 0          # exemples d'apprentissage (par séquence, offsets 0 et 1)
& $py scripts\train_mos_unet.py --tag essai                              # apprentissage et réglages sur la validation
& $py scripts\quantize_int8.py --model $env:EVSTEREO_DATA\models\unet_mos_essai.pt   # réseau INT8 (étalonnage sur l'apprentissage)
& $py scripts\evaluate.py --split val --out runs\validation.json        # qualité et latence
& $py scripts\evaluate.py --split test --out runs\test.json
& $py scripts\eval_depth_gt.py --out runs\profondeur.json               # précision 3D par rapport au LiDAR
& $py scripts\bench_stereo.py --out runs\stereo_bandes.json             # stéréo : image entière ou bandes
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
