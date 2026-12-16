# Protocole : caméra événementielle contre caméra classique (écrit le 10/12/2026, avant toute mesure)

## Question
À matériel égal (même PC, même processeur), une caméra classique de DSEC (20 images/s) suivie d'un détecteur
d'objets courant réagit-elle plus vite, et trouve-t-elle mieux les objets en mouvement, que la chaîne
événementielle finale (réseau INT8) ?

## Méthodes
- Chaîne événementielle finale, inchangée ; ses objets sont réduits à leur boîte.
- Sur les images couleur rectifiées de la caméra gauche de DSEC, détecteurs pré-entraînés sur COCO, sans
  réapprentissage :
  - YOLO11n (OpenVINO FP32, 640 × 640) ;
  - SSDLite320-MobileNetV3 (PyTorch FP32) ;
  - Faster R-CNN ResNet-50 FPN (PyTorch FP32, référence lourde).

  Classes gardées : personne, vélo, voiture, moto, bus, camion. Filtre de mouvement par compensation du
  mouvement de la caméra (ORB + homographie) ; détail dans `scripts/eval_frames.py`.

## Compte (le même pour toutes les méthodes)
- Objets vrais : composantes du masque DSEC-MOS d'au moins 100 pixels, lignes < 440, réduites à leur boîte.
- Appariement un-à-un par IoU de boîtes ≥ 0,5 ; à titre indicatif, IoU ≥ 0,3. Précision, rappel, F1, avec IC 95 %
  par bootstrap en blocs d'une seconde.
- Ce compte diffère de celui de `scripts/evaluate.py` (masques de pixels actifs) ; les chiffres de la chaîne événementielle ne
  sont donc pas les mêmes que dans `test_int8.json`.

## Temps
- Calcul par image mesuré sur le même PC, lecture du fichier exclue.
- Réaction de la caméra classique à 20 images/s : attente moyenne de 25 ms (au plus 50 ms) plus le calcul ; une
  image sur k = ⌈p95 du calcul / 50 ms⌉ est traitée.
- Temps de pose et de transfert négligés, à l'avantage de la caméra classique.
- La chaîne événementielle garde sa réaction en mode continu.

## Choix et regards
- Seuils de score et de mouvement de chaque détecteur choisis sur la validation (04_e, fin de 09_b), en
  maximisant le F1 à IoU 0,5.
- Mesure faite une seule fois sur le test (13_a jour, 09_e nuit) et sur 13_b. C'est un regard de plus sur ces
  séquences pour la chaîne événementielle, sans aucun changement de celle-ci.
- Résultats rapportés quels qu'ils soient, y compris s'ils sont défavorables à la chaîne événementielle.

## Réserves connues d'avance
- Les détecteurs n'ont pas été réentraînés sur DSEC ; YOLO n'est pas quantifié (le réseau événementiel l'est).
- L'alignement néglige la translation de 4,4 cm entre les deux caméras.
- La caméra de DSEC tourne à 20 images/s ; une caméra plus rapide réduirait l'attente.

## Choix sur la validation (11/12/2026)
- Seuils de score : YOLO 0,4 ; SSDLite 0,2 ; Faster R-CNN 0,7.
- Filtre de mouvement écarté pour les trois détecteurs : il fait baisser le F1 à chaque seuil. Sur SSDLite, le
  seuil de 0,01 ne change presque rien.
- Le modèle de réaction de la caméra classique a été remplacé avant le test par une simulation image par image
  (`frame_reaction`). L'ancienne règle comptait YOLO comme s'il ne traitait qu'une image sur deux dès que le
  p95 dépassait 50 ms.

## Résultats de la mesure unique (test et 13_b, IoU de boîtes ≥ 0,5)

| Méthode | Test : P / R / F1 [IC 95 %] | 13_a / 09_e (F1) | Test : réaction moy. (p95) | 13_b : F1 ; réaction |
|---|---|---|---|---|
| Événements (chaîne INT8) | 40,9 / 25,2 / 31,2 % [27,1 ; 36,3] | 34,8 / 29,2 % | **41 (67) ms** | 29,4 % ; **49 ms** |
| YOLO11n, caméra 20 images/s | 73,1 / 41,9 / **53,3 %** [48,5 ; 59,8] | 71,5 / 42,4 % | 68 (94) ms | **41,8 %** ; 98 ms |
| SSDLite, caméra 20 images/s | 15,7 / 5,4 / 8,0 % | 9,1 / 7,6 % | 52 (75) ms | 5,5 % ; 57 ms |
| Faster R-CNN, caméra 20 images/s | 46,7 / 61,6 / 53,1 % | 63,2 / 48,6 % | 3 296 ms | 28,5 % ; 3 457 ms |

À IoU ≥ 0,3, le F1 en test est de 46,3 % pour les événements, 60,9 % pour YOLO, 15,6 % pour SSDLite et 61,2 %
pour Faster R-CNN. Fichiers : `outputs/images/<méthode>_{val,test,nouveau}.json`.

**Lecture.** La caméra classique avec YOLO11n trouve mieux les objets mobiles, de jour comme de nuit. La chaîne
événementielle réagit plus vite : 27 ms de moins en moyenne en test, 49 ms de moins sur 13_b, et elle calcule
moins par étape. SSDLite est trop faible sur ces images. Faster R-CNN n'est pas utilisable en temps réel sur ce
processeur.

## Simulation de cadence (11/12/2026, sans nouvelle mesure : temps de calcul du test rejoués, `outputs/images/cadence.json`)

Réaction moyenne (p95) en ms d'une caméra classique selon sa cadence, avec les temps de calcul mesurés en test :

| Cadence | 20 i/s | 30 i/s | 60 i/s | 120 i/s | 240 i/s | 1000 i/s |
|---|---|---|---|---|---|---|
| YOLO11n (test) | 68 (94) | 79 (108) | 71 (96) | 67 (91) | 65 (88) | 63 (87) |
| SSDLite (test) | 52 (75) | 44 (61) | 49 (67) | 45 (61) | 42 (59) | 41 (57) |
| YOLO11n (13_b) | 98 (142) | 97 (133) | 89 (121) | 85 (116) | 83 (114) | 81 (112) |

La chaîne événementielle réagit en 41 ms (p95 67) en test et en 49 ms (p95 82) sur 13_b.

**Lecture.** Au-delà de 20 images/s, c'est le calcul du détecteur qui limite la réaction, plus l'attente de
l'image : la réaction tend vers environ 1,5 fois le calcul. YOLO11n reste plus lent que la chaîne événementielle
à toute cadence. Seul SSDLite la rattrape, à très haute cadence, mais avec un F1 de 8 %.

Les petites variations non monotones (30 i/s moins bon que 20 i/s) viennent du calage entre la période de la
caméra et le temps de calcul.

## Mise à jour : chaîne à deux caméras (16/12/2026)

La chaîne a changé (`outputs/protocole_role_stereo.md`). Les boîtes des détecteurs sur images sont celles de la mesure du 11/12 ;
leurs temps sont remesurés sans le filtre de mouvement écarté, YOLO11n dans la même session que la chaîne (`outputs/temps_2C.json`).

| Méthode | Test : F1 | Test : réaction moy. (cas défavorable) | 13_b : F1 ; réaction |
|---|---|---|---|
| Événements (chaîne à deux caméras) | 37,7 % | **35 (57) ms** | 38,1 % ; 35 ms |
| YOLO11n, 20 images/s | **53,3 %** | 57 (80) ms | 41,8 % ; 57 ms |
| SSDLite, 20 images/s | 8,9 % (sans filtre) | 41 (64) ms | 5,4 % ; 40 ms |

Cadence simulée, YOLO11n en test : 57 / 53 / 57 / 53 / 51 / 49 ms à 20 / 30 / 60 / 120 / 240 / 1 000 images/s
(`outputs/images/cadence_2C_*.json`). Les deux tableaux précédents concernent l'ancienne chaîne.
