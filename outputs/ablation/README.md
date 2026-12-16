# Règles de la chaîne qui utilisent la stéréo (validation seulement)

Deux règles : un objet n'est retenu que s'il a au moins 5 disparités mesurées (exigence 3D), et s'il n'est pas à plus de 4 m
au-dessus de la caméra (filtre de hauteur). Le test et `13_b` n'ont pas été regardés.

Commandes : `python scripts/evaluate.py --split val --ablation hauteur|3d --out outputs/ablation/val_2C_sans_<…>.json`,
puis `python scripts/apparie.py --out <json>` (écarts appariés, bootstrap par blocs d'une seconde, mêmes blocs).

## Chaîne actuelle, à deux caméras (16/12/2026, référence `outputs/validation_2C.json`)

| Variante | Précision | Rappel | F1 | Objets / étape |
|---|---|---|---|---|
| Chaîne finale (3D exigée + hauteur ≤ 4 m) | 83,5 % | 71,1 % | 76,8 % | 1,58 |
| Sans filtre de hauteur | 82,3 % | 71,1 % | 76,3 % | 1,60 |
| Sans exigence 3D ni filtre de hauteur | 82,3 % | 71,1 % | 76,3 % | 1,60 |

Filtre de hauteur : précision +1,2 pt [0,0 ; 3,3], rappel 0, F1 +0,5 pt [0,0 ; 1,6]. La règle des 5 disparités n'écarte plus rien :
depuis la correction du bord gauche, chaque groupe retenu a des disparités.

## Version précédente, à une caméra (11/12/2026, référence `outputs/validation_int8_bandes.json`)

| Variante | Précision | Rappel | F1 | Objets / étape |
|---|---|---|---|---|
| Chaîne finale (3D exigée + hauteur ≤ 4 m) | 77,0 % | 66,5 % | 71,3 % | 1,60 |
| Sans filtre de hauteur | 75,1 % | 66,5 % | 70,5 % | 1,64 |
| Sans exigence 3D ni filtre de hauteur | 71,5 % | 68,0 % | 69,7 % | 1,75 |

Écarts appariés (chaîne − variante, IC 95 %) :
- sans hauteur : précision +1,8 pt [0,0 ; 4,3], rappel 0, F1 +0,8 pt [0,0 ; 2,0] ;
- sans 3D : précision **+5,5 pts [2,1 ; 9,1]**, rappel −1,5 pt [−2,8 ; 0,0], F1 +1,7 pt [0,0 ; 3,9].

Lecture : le filtre de hauteur gagnait 1,8 point. Le reste des 5,5 points venait de la règle des 5 disparités, qui écartait 40
objets, tous au bord gauche de l'image, où StereoBM ne mesurait alors rien : elle retirait une zone aveugle, pas de mauvais
appariements.
