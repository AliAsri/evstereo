# Apport de la stéréo à la détection (validation seulement, 11/12/2026)

Question : la stéréo fait-elle plus que donner la distance ? Deux règles de la chaîne finale l'utilisent :
un objet n'est retenu que s'il a au moins 5 disparités mesurées (exigence 3D), et s'il n'est pas à plus de 4 m
au-dessus de la caméra (filtre de hauteur). Le test et 13_b n'ont pas été regardés.

Commandes : `python scripts/evaluate.py --split val --ablation hauteur|3d --out outputs/ablation/val_sans_<…>.json`,
puis `python scripts/apparie.py --out <json>` (écarts appariés, bootstrap par blocs d'une seconde, mêmes blocs).
Référence : `outputs/validation_int8_bandes.json` (chaîne actuelle ; détections identiques à `validation_int8.json`).

| Variante | Précision | Rappel | F1 | Objets / étape |
|---|---|---|---|---|
| Chaîne finale (3D exigée + hauteur ≤ 4 m) | 77,0 % | 66,5 % | 71,3 % | 1,60 |
| Sans filtre de hauteur | 75,1 % | 66,5 % | 70,5 % | 1,64 |
| Sans exigence 3D ni filtre de hauteur | 71,5 % | 68,0 % | 69,7 % | 1,75 |

Écarts appariés (chaîne − variante, IC 95 %) :
- sans hauteur : précision +1,8 pt [0,0 ; 4,3], rappel 0, F1 +0,8 pt [0,0 ; 2,0] ;
- sans 3D : précision **+5,5 pts [2,1 ; 9,1]**, rappel −1,5 pt [−2,8 ; 0,0], F1 +1,7 pt [0,0 ; 3,9].

Lecture : la stéréo retire environ 9 % des détections (1,75 → 1,60 par étape), surtout de fausses ; le gain de
précision est net (intervalle loin de 0), au prix d'un peu de rappel ; le gain de F1 est petit et à la limite du
bruit. Le filtre de hauteur agit surtout de nuit (09_b : précision 76,9 → 82,0 %). Les temps des trois exécutions
viennent de sessions différentes et ne sont pas comparables entre eux ; le poste « objets », où elles s'appliquent, reste vers 1,5–2 ms dans les trois : leur coût est négligeable.
