# Rôle de la stéréo : protocole (écrit le 15/12/2026, avant toute mesure)

Ordre : choix de la recette (`protocole_reentrainement.md`), puis A, puis B. La chaîne est ensuite figée, et C et D
sont mesurés avec le test et `13_b`, une seule fois. A et B ne sont essayés qu'une fois chacun.

## A. Taille réelle
Un objet à la profondeur Z mesure h·Z/f mètres de haut et l·Z/f mètres de large. Il est écarté au-delà d'une hauteur
ou d'une largeur maximale. Hauteurs essayées : 3, 4, 5 m ; largeurs : 4, 6, 10, 15 m ; ou aucune limite.
Validation, chaîne complète. Adopté si le F1 augmente avec un intervalle apparié à 95 % excluant 0.

## B. Réseau à deux caméras
Entrée : la grille des événements droits rectifiés (50 ms, 5 tranches) en plus des deux grilles gauches, soit 15 canaux.
Même réseau, même recette, mêmes lieux retirés et deux graines, comme pour le choix de la recette.
Adopté si le F1 moyen sur les lieux non appris gagne au moins 2 points sur le réseau à une caméra, avec un intervalle
excluant 0. Le temps ajouté (rectification et grille droites, réseau) est mesuré et rapporté dans tous les cas ; si la
réaction augmente de plus de 5 ms, le réseau n'est pas adopté, car la latence est le critère principal.

## C. Résultats selon la distance
Distance vraie d'un objet mobile : LiDAR (`04_e`, fin de `09_b`, `09_e`). Classes fixées ici : proche, moins de 15 m ;
moyen, de 15 à 30 m ; loin, plus de 30 m. À chaque classe : nombre d'objets, rappel, erreur de profondeur.
Les objets sans mesure LiDAR sont comptés à part.

## D. Priorité
Chaque objet détecté reçoit sa classe d'après la distance stéréo. Mesure : part des objets dont la classe est la
bonne selon le LiDAR, et part des objets proches annoncés plus loin qu'ils ne sont.

## E. Temps d'un réseau stéréo (ajouté le 15/12, avant toute mesure)
Question : un réseau stéréo pourrait-il remplacer StereoBM sans allonger la réaction ? Seul le temps est mesuré.
Un petit réseau stéréo non entraîné (extraction commune aux deux images, volume de corrélation, quelques convolutions)
est exécuté par OpenVINO sur le processeur, sur les mêmes bandes et la même plage de disparité que StereoBM.
Mesure après le test et YOLO11n, processeur libre, sur la validation : trois passages, médiane, dans la même session
que StereoBM. Le réseau n'est pas entraîné et sa précision n'est pas évaluée : le résultat sert de réponse ou de
perspective, jamais à changer la chaîne. La taille du réseau est rapportée avec le temps.

### Précisions pour B (16/12/2026, avant tout apprentissage)
La recette R1 n'a pas été retenue : B utilise donc la recette actuelle (6 époques) et se compare aux deux réseaux R0 déjà
appris sur les mêmes 9 séquences. La symétrie gauche-droite est retirée pour B : elle inverserait le signe de la disparité
entre les deux caméras. C'est la seule différence de recette.

## Résultat de A (16/12/2026, `verifications_2026-12-15/taille_reelle.txt`)
Aucun réglage n'augmente le F1 de validation (70,7 % sans filtre). Le moins mauvais (largeur ≤ 15 m) perd 0,5 point
[−1,2 ; −0,1] ; les limites plus serrées perdent jusqu'à 22 points. Le filtre retire surtout des objets justes : la
précision bouge d'un point environ, le rappel baisse. **Piste A non adoptée**, aucun code ajouté à la chaîne.

### Précisions pour C et D (16/12/2026, avant toute mesure)
Calculés par `scripts/eval_depth_gt.py`, dans la même exécution que l'erreur de profondeur.
- C, rappel : objets vrais définis comme dans `evaluate.py` (au moins 50 pixels actifs, retrouvé si 20 pixels
  détectés tombent dedans). Distance vraie : médiane des points LiDAR à l'intérieur du masque vrai, sans élargissement,
  au moins 5 points ; sinon l'objet est compté « sans LiDAR ».
- C, profondeur : objets détectés mobiles, erreur et distance vraie de la définition principale (7 × 7).
- D : objets détectés qui ont une distance vraie (7 × 7), tous, puis mobiles seulement. Trois nombres : classe juste,
  objets proches annoncés plus loin, objets annoncés proches qui ne le sont pas.

## Résultat de B (16/12/2026, `verifications_2026-12-15/recettes_2c.txt` et `temps_2cam.txt`)
**Qualité** : F1 moyen sur les trois séquences retirées, une caméra 66,4 %, deux caméras 70,8 %. Écart +4,4 points,
intervalle à 95 % [1,7 ; 6,8]. Le gain est de nuit (`09_b` : de 46–51 % à 61–62 %) ; de jour, pas d'écart net (`14_b`,
`14_c`) ; `04_e`, indicative, gagne de 59–60 % à 62–69 %.

**Temps** : première mesure, 4,4 ms de calcul ajoutés, soit environ 6,6 ms de réaction : au-dessus de la limite de 5 ms.
La grille d'événements comptait pour 3,9 ms, parce que chaque fil relisait tous les événements. Cette fonction a été
réécrite (votes entiers, un volume par fil, seulement les lignes lues par le réseau), sans changer la grille : écart
maximal 4·10⁻¹⁶. Les deux variantes en profitent. Deuxième mesure, dans les mêmes conditions : 2,1 ms de calcul
ajoutés, soit environ 3,2 ms de réaction. Les deux conditions sont remplies, la seconde après cette accélération.

### Témoin (écrit le 16/12/2026 à 5 h, avant son apprentissage)
B diffère de R0 par deux choses : la deuxième caméra et le retrait de la symétrie gauche-droite. Témoin : une caméra,
sans symétrie, même recette, mêmes séquences, deux graines.
- Si B dépasse le témoin avec un intervalle excluant 0, le gain est attribué à la deuxième caméra et B est adopté.
- Sinon, le gain n'est pas attribué à la deuxième caméra. Le témoin, plus simple et plus rapide, est alors adopté s'il
  dépasse R0 selon la règle d'origine (2 points, intervalle excluant 0) ; sinon le réseau actuel est gardé.
- Aucun autre réseau n'est essayé ensuite.
Réseau adopté : réappris sur les 12 séquences (graine 0), quantifié, seuils choisis sur la validation avec la chaîne
complète. Garde-fou inchangé : F1 de validation au plus un point sous la chaîne actuelle (70,7 %), sinon elle est gardée.

## Résultat du témoin (16/12/2026, `verifications_2026-12-15/recettes_temoin.txt`)
F1 moyen sur les trois séquences retirées : R0 66,4 %, témoin 68,9 %, deux caméras 70,8 %.
- Deux caméras contre témoin : +2,0 points, intervalle à 95 % [0,1 ; 4,1]. Il exclut 0 : **B est adopté**, selon la règle.
- Témoin contre R0 : +2,4 points [−0,4 ; 4,4]. Écart non établi.

*Correction du 16/12 :* les premiers textes donnaient la moyenne des tirages du bootstrap au lieu de l'écart observé
(+4,2, +2,2 et +2,1 au lieu de +4,4, +2,0 et +2,4). Les intervalles, et donc les décisions, ne changent pas.


À dire avec ce résultat : un peu plus de la moitié des 4,4 points vient du retrait de la symétrie, pas de la deuxième caméra. La
borne basse (0,1) est très proche de 0 ; avec une variante du bootstrap (blocs circulaires), l'intervalle est [−0,1 ; 4,0]. L'intervalle ne couvre que le choix des instants, pas la variation entre
apprentissages (deux graines seulement). Le gain de la deuxième caméra est de nuit (`09_b` : 52–56 % pour le témoin,
61–62 % avec deux caméras) ; de jour elle n'apporte rien de visible, et `14_c` baisse un peu (74–75 % contre 72 %).
Aucune autre graine ni aucun autre réseau n'est essayé.

### Trois graines de plus (17/12/2026, après coup)
Écart à la ligne précédente, fait pour vérifier le gain ; la chaîne figée ne change pas. Règle écrite avant : gain confirmé si
l'écart des graines nouvelles est positif et si l'intervalle sur les 5 graines (tirage des graines et de blocs de 5 s) est
entièrement au-dessus de 0. Mêmes réglages que pour les deux premières graines.
- Graines nouvelles (2, 3, 4) : +3,2 points [0,2 ; 6,3].
- Cinq graines : témoin 68,0 %, deux caméras 70,7 %, écart **+2,7 points [−0,1 ; 5,6]**. L'intervalle touche 0 : **gain non établi**.
- Par séquence : `09_b` (nuit) +8,5, `14_b` +0,4, `14_c` −0,9.

## Chaîne figée (16/12/2026, avant la mesure finale)
Réseau `unet_mos_2C_12seq_int8` (empreinte du fichier .bin : 10ca461e4a4897b5), seuil 0,3, pic 0,99, au moins 20 pixels, choisis sur la
validation avec la chaîne complète parmi les 75 réglages prévus (`verifications_2026-12-15/reglages_2C.txt`). Le pic retenu
est la plus haute valeur essayée ; la grille n'a pas été étendue. Stéréo : 160 disparités, marge vide à gauche.
Validation : P 83,5 R 71,1 F1 76,8 [71,9 ; 87,3], un-à-un 66,5 (chaîne précédente, même stéréo : F1 70,7). Garde-fou respecté.

**Mesure finale.** Le test et `13_b` ont déjà servi à mesurer la chaîne précédente : c'est donc un regard de plus sur ces
séquences, à signaler. Qualité (détection, profondeur, C et D) : une fois, maintenant. Temps : plus tard, après un
redémarrage, dans la même session que YOLO11n ; les objets seront identiques. Quel que soit le résultat, la chaîne n'est
plus changée et les chiffres sont rapportés.

## Résultat de la mesure finale, qualité (16/12/2026, une exécution)
Fichiers : `test_2C.json`, `test_13_b_2C.json`, `profondeur_2C.json`, `images/events_*_2C.json`. Les temps contenus dans ces
fichiers ne sont pas ceux à rapporter (mesure avant redémarrage). Écarts appariés avec la chaîne précédente (blocs d'1 s) :

| | Précédente P / R / F1 | Deux caméras P / R / F1 | Écart de F1 |
|---|---|---|---|
| Validation | 77,0 / 66,5 / 71,3 | 83,5 / 71,1 / 76,8 | +5,5 [1,6 ; 9,7] |
| Test | 74,8 / 55,3 / 63,6 | 87,0 / 51,9 / 65,0 [58,6 ; 70,1] | **+1,4 [−3,2 ; 5,0]** |
| `13_b` | 62,8 / 67,4 / 65,1 | 83,1 / 67,4 / 74,5 [67,2 ; 83,3] | +9,4 [1,2 ; 19,2] |

- **Test** : la précision gagne 12,1 points [7,4 ; 16,2] ; le rappel change de −3,5 [−8,9 ; 1,2]. Le gain de F1 n'est pas
  établi. De nuit (`09_e`), F1 62,4 contre 63,1 : le gain de nuit vu sur les lieux retirés ne se retrouve pas.
- **Objets nouveaux, test (63)** : retrouvés dès l'apparition 27 % (avant 35 %), en 200 ms 44 % (avant 54 %).
- **Profondeur, objets mobiles** : jour (`04_e`, validation) 4,2 % d'erreur médiane (avant 4,1 %), 15 % au-delà de 25 % (avant
  19 %) ; nuit (`09_e`, test) 11,1 % (avant 8,6 %), 37 % au-delà de 25 % (avant 28 %) : **moins bonne de nuit**. Diagnostic sur
  la validation (`profondeur_cause.txt`) : la plage de 160 disparités n'en est pas la cause principale ; la baisse vient avec le
  nouveau réseau, qui retient d'autres objets (54 puis 63 mesurés de nuit). Le mécanisme exact n'est pas établi.
- **Boîtes (IoU ≥ 0,5)** : test 37,7 % (avant 31,2 ; YOLO11n 53,3) ; `13_b` 38,1 % (avant 29,4 ; YOLO11n 41,8).
- **C, rappel selon la distance** (proche / moyen / loin) : `04_e` 86 / 62 / 71 % (22, 73, 96 objets) ; `09_e` 67 / 56 / 46 %
  (51, 354, 322). Erreur de profondeur médiane : `04_e` 2,4 / 3,9 / 4,7 % ; `09_e` 5,7 / 8,8 / 18,6 %.
- **D, priorité, objets mobiles** : classe juste 121/136 (89 %) sur `04_e`, 244/353 (69 %) sur `09_e`. Objet proche annoncé plus
  loin : 0/17 et 2/55. Annoncé proche à tort : 8/25 et 64/117. Un objet proche est donc rarement manqué par la stéréo
  une fois détecté, mais de nuit plus de la moitié des annonces « proche » sont fausses.

La chaîne n'est pas changée à la suite de ces résultats, comme écrit plus haut.

## Résultat de la mesure finale, temps, et piste E (16/12/2026, 13 h 09 à 13 h 30, `outputs/temps_2C.json`)
PC redémarré, sur secteur, trois passages, médiane, toutes les méthodes dans la même session. Objets identiques à ceux de
la mesure de qualité, à chaque passage.

| Réaction moyenne (cas défavorable) | Test | `13_b` |
|---|---|---|
| Chaîne à deux caméras | **35 (57) ms** | 35 (57) ms |
| Chaîne précédente, une caméra | 35 (56) ms | 34 (54) ms |
| YOLO11n, caméra à 20 images/s, sans filtre | 57 (80) ms | 57 (80) ms |

- Les 47 ms publiés avaient été mesurés dans une session plus lente : la même ancienne chaîne donne ici 35 ms. **La nouvelle
  chaîne n'est pas plus rapide que l'ancienne** ; le temps de la deuxième caméra est compensé par la grille accélérée.
- Les temps dépendent de l'état du PC : seuls les écarts dans une même session se comparent. Écart avec YOLO11n : environ 22 ms
  (corrigé le 17/12 : environ 12 ms, 38 contre 50 ms ; l'ancien temps de YOLO11n comptait une copie d'image, voir `temps_comparaison.json`).
- Piste E, validation, 350 instants : StereoBM 5,7 ms, petit réseau stéréo non entraîné (37 160 paramètres) 8,5 ms, soit 2,8 ms
  de calcul de plus (environ 4 ms de réaction). C'est une borne basse : un réseau précis serait plus grand. Perspective.

## Mesures annexes de la chaîne figée (16/12/2026, validation, même session que les temps)
- Cœurs (6 / 4 / 2 / 1) : réaction 35 / 38 / 51 / 75 ms, mêmes objets (`outputs/coeurs/*_2C_*`).
- FP32 : réaction 43 ms, F1 76,4 % ; INT8 : 35 ms, 76,8 % ; écart de F1 +0,4 [−0,1 ; 1,0].
- Sans filtre de hauteur : F1 76,3 % ; sans la règle des 5 disparités, rien ne change (`outputs/ablation/`).
- Stéréo : image entière 12,4 ms, bandes 6,0 ms, mêmes objets aux 348 instants (`outputs/stereo_bandes_2C.json`).
