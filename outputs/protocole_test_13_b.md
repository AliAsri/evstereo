# Protocole du nouveau test : `zurich_city_13_b` (écrit le 10/12/2026, avant tout téléchargement et toute mesure)

## Pourquoi cette séquence

`zurich_city_13_b` est la seule séquence annotée de DSEC-MOS (313 masques) qui n'a servi ni à l'apprentissage
(12 séquences), ni à la validation (`04_e`, fin de `09_b`), ni au test utilisé jusqu'ici (`13_a`, `09_e`). Aucun
résultat de la chaîne n'a jamais été calculé dessus.

## Ce qui est mesuré

- **Chaîne** : exactement celle du 10/12/2026 (`LearnedConfig()` par défaut, modèle `unet_mos_EP_12seq.pt`,
  OpenVINO, mode continu), sans aucun changement de réglage, de seuil, de modèle ni de code de la chaîne.
- **Commande**, lancée **une seule fois** :
  `python scripts/evaluate.py --split nouveau --out outputs/test_13_b.json`
- **Mesures** : celles de `evaluate.py` ; aucune mesure nouvelle n'est ajoutée après avoir vu le résultat :
  - temps de calcul, rectification comprise, et réaction ;
  - précision, rappel, F1 avec IC 95 % par bootstrap en blocs, F1 un-à-un, IoU pixel ;
  - délai de première détection et rappel selon la vitesse, avec les tranches 0 / 30 / 70 px/s ;
  - J et F de DSEC-MOS.
- **Pas de mesure 3D** : `13_b` est une séquence de test DSEC, sans disparité LiDAR publiée.

## Contrôles autorisés avant la mesure (ils ne regardent pas la sortie de la chaîne)

- fichiers lisibles, nombre d'horodatages = nombre de masques + 2, plage temporelle des événements ;
- alignement des masques sur les événements rectifiés, contrôlé comme pour les autres séquences : recouvrement des
  pixels actifs et du masque vrai, sans exécuter le détecteur ;
- jour ou nuit, déduit des événements ou de la description de DSEC.

Si un contrôle échoue (fichier corrompu, masques décalés), la cause est corrigée dans la lecture des données
uniquement, jamais dans la chaîne. Le correctif est consigné ici avant la mesure.

## Règles de compte rendu

- Le résultat est rapporté **quel qu'il soit**, à côté du test existant, sans le remplacer.
- Aucun choix de la chaîne n'est modifié après ce résultat. Si une amélioration paraît utile ensuite, elle ne pourra
  pas être évaluée sur `13_b`.
- Réserves connues d'avance :
  - `13_b` est probablement enregistrée au même endroit et le même jour que `13_a`, déjà regardée ; elle n'est donc
    pas indépendante du test existant ;
  - elle est courte (313 instants, environ 16 s), d'où un intervalle de confiance large ;
  - la ville est la même que pour l'apprentissage.

## Contrôles faits avant la mesure (10/12/2026, chaîne non exécutée)

- Téléchargement : 4 fichiers de `https://download.ifi.uzh.ch/rpg/DSEC/test/zurich_city_13_b/`, tailles conformes
  (événements gauches 378 095 121 o, droits 326 003 668 o) ; extraits dans `<données>/zurich_city_13_b/`.
- 315 horodatages pour 313 masques (comme `13_a` : 379 pour 377) ; 15,7 s ; les événements gauches et droits couvrent
  toute la séquence ; 11,9 M événements/s à gauche (8,1 pour `13_a`). Séquence de jour.
- Alignement des masques : la densité d'événements actifs (10 ms) dans le masque, rapportée à celle hors masque, est
  plus basse que sur `13_a` (0,83 contre 1,29), mais aucun décalage spatial (± 30 px) ni temporel ne l'améliore, et
  les contours des masques tombent sur les véhicules. La densité basse vient de la chaussée texturée, qui remplit le
  bas de l'image d'événements. Aucune correction n'est nécessaire.

## Résultat de la mesure unique (10/12/2026, `outputs/test_13_b.json`)

| Mesure | `13_b` (nouveau test, jour, 313 instants) |
|---|---|
| Calcul moyen / médian / p95 / max | 36,2 / 37,4 / 46,8 / 97,8 ms |
| Postes : rectification / détecteur / stéréo / objets | 4,3 / 18,4 / 12,1 / 1,4 ms |
| Réaction moyenne / pire cas (p95) | 56 / 92 ms |
| Précision / rappel / F1 | 63,4 [51,4 ; 74,5] / 65,4 [54,5 ; 82,9] / **64,4 % [55,7 ; 74,8]** |
| Un-à-un : précision / rappel / F1 | 57,1 / 60,4 / 58,7 % |
| IoU pixel | 48,7 % |
| Objets nouveaux : retrouvés dès le 1er instant / en 200 ms / jamais | 7 : 43 % / 57 % / 0 |
| Rappel selon la vitesse (< 30 / 30–70 / > 70 px/s) | 70,1 (184) / 67,3 (55) / 59,3 % (91) |
| J / F / J & F (DSEC-MOS) | 28,6 / 38,3 / 33,5 % |

Rapporté sans changement de la chaîne et sans nouvelle exécution. Le calcul est plus long que sur `13_a`
(31,1 ms) ; la séquence produit 47 % d'événements de plus par seconde (rectification et grille de voxels plus
longues). Une étape isolée a pris 97,8 ms ; elle n'a pas été expliquée ni retirée.

## Deuxième regard : adoption du réseau INT8 (10/12/2026, écrit avant la mesure)

Après la mesure unique ci-dessus, le réseau a été quantifié en INT8 (`scripts/quantize_int8.py`, étalonnage sur
les seules séquences d'apprentissage). Le choix a été fait sur la validation uniquement (F1 71,3 % contre 71,8 %,
réaction 40 ms contre 49 ms avec 6 cœurs), sans regarder `13_b` ni le test. La chaîne INT8 est mesurée **une fois**
sur `13_b` (`outputs/test_13_b_int8.json`). C'est un deuxième regard sur cette séquence ; le résultat FP32 ci-dessus
reste le seul obtenu sans aucun choix fait après coup sur la chaîne.
