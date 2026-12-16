# Protocole du réentraînement (écrit le 15/12/2026, avant tout apprentissage)

**But** : améliorer le rappel, surtout de nuit, sans changer l'architecture (même temps de calcul).

**Constat** (apprentissage et validation seulement) : sur la validation, 144 des 214 objets manqués ont une
probabilité inférieure à 0,3 ; le réseau est donc en cause, pas la stéréo. De nuit, l'image est saturée de bruit
(`09_b` : 100 % des pixels actifs en 50 ms, contre 45 à 88 % de jour).

**Pourquoi une autre séparation** : la validation officielle (`04_e`, fin de `09_b`) vient des mêmes lieux que
l'apprentissage ; elle ne peut pas dire si une recette généralise mieux. Les recettes sont donc comparées sur des
séquences entières, de lieux absents de l'apprentissage : `09_b` (nuit), `14_b` et `14_c` (jour).
Apprentissage : les 9 autres séquences (`04_b/c/d/f`, `00_a/b`, `01_c/d/e`). `04_e` est donnée à titre indicatif.

**Recettes**
- R0 : recette actuelle (6 époques).
- R1 : 12 époques ; un exemple sur deux reçoit un bruit de fond (événements ON et OFF tirés au hasard, densité
  au hasard) ; agrandissement ou réduction au hasard de 0,7 à 1,4.
- Une troisième recette (poids plus fort pour les petits objets) était prévue. Elle a été retirée le 15/12, avant
  tout résultat de comparaison, pour limiter le nombre d'essais.

**Mesure** : F1 objet du masque (règle d'origine) à chaque séquence retirée, moyenne des trois séquences ; seuil,
taille et pic choisis sur la même grille pour chaque recette. Écart apparié par blocs d'une seconde.

**Choix**
1. La recette au meilleur F1 moyen est retenue si elle dépasse R0 d'au moins 2 points et si l'intervalle à 95 % de
   l'écart exclut 0, avec deux graines. Sinon le réseau actuel est gardé.
2. La recette retenue est réapprise sur les 12 séquences, puis quantifiée ; réglages choisis sur la validation
   officielle avec la chaîne complète. Elle est adoptée si le F1 de validation n'est pas inférieur de plus d'un point
   à celui de la chaîne actuelle (71,3 %) et si le rappel ne baisse pas.
3. Aucun autre essai n'est fait ensuite : si R1 n'est pas retenue, le réseau actuel reste.
4. Le test et `13_b` sont mesurés une fois, chaîne figée. Le résultat est rapporté, même s'il est moins bon ; il ne
   sert à aucun nouveau choix. C'est un regard de plus sur ces séquences, à signaler.

## Résultat (16/12/2026, `verifications_2026-12-15/recettes.txt`)
F1 moyen sur les trois séquences retirées : R0 66,4 %, R1 68,8 %. Écart R1 − R0 : +2,4 points, intervalle à 95 %
[−0,7 ; 5,1]. Le gain est de nuit (`09_b` : de 46–51 % à 54–57 %) ; `14_c` perd environ 2 points.
L'intervalle contient 0 : **R1 n'est pas retenue, le réseau actuel est gardé** (règle 1), sans autre essai (règle 3).
Entre les deux graines de R0, le F1 moyen change de 2,4 points (65,2 et 67,6 %), et de 5 points de nuit.
