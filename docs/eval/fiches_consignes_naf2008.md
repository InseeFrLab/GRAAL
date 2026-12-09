# Fiches de consignes SIRENE et MatchVerifier : évaluation (NAF 2008)

_Décembre 2026. Version agrégée, sans libellé ni nom d'annotateur : les libellés sont
soumis au secret statistique. Les sorties détaillées restent en local, sous `data/eval/`
(dossiers ignorés par git)._

## En bref

> **Mise à jour du 9 décembre (section 0000) : `json` et `explore_skills` sur les 6 732
> paires, avec intervalles de confiance.**
> - Les conclusions des deux tirages de 300 paires se confirment sur toute la population,
>   avec des intervalles étroits.
> - `explore_skills` fait mieux que `json` sur tous les critères : verdicts justes +2,1
>   points [+1,5 ; +2,8], rejets à tort −2,1 points, précision des signalements +9 points.
> - Par rapport à `explore_skills` seul, la cascade `cascade_rejet` perd **8,9 points de
>   rappel des erreurs [−10,4 ; −7,5]** et gagne 1,8 point sur les rejets à tort
>   [−2,2 ; −1,5], pour 4,6 s par ligne au lieu de 7,2 s.
> - Aucun signe que les skills aient été écrits en regardant la partie découverte : tous
>   les modes, `json` et le run de référence compris, font un peu moins bien sur la
>   découverte que sur la partie mise de côté.
> - **Déclencheur de la cascade** : reprendre aussi les codes que `json` accepte avec un
>   `p_match` sous 0,99 (20 % de reprises au lieu de 14 %) divise par deux la perte de
>   rappel face à `explore_skills` seul (−4,5 points au lieu de −8,9), pour 0,7 s de plus
>   par ligne et 0,9 point de rejets à tort en plus.
> - **Hors échantillon** : sur le reste de la campagne 2024 (4 026 paires jamais vues,
>   taux d'erreur de 34 %), les mêmes écarts se retrouvent. `p<0,99` ramène la perte de
>   rappel face à `explore_skills` de 7,6 à 4,8 points.

> **Mise à jour du 5 décembre (section 000) : le mode `explore` avec skills fonctionne.**
> - Le modèle navigue dans les notices, cherche dans les consignes et charge des skills de
>   codage tirés des fiches.
> - Sur la triple annotation, il corrige 38 verdicts pour 15 cassés (bruit : 13 pour 14).
>   Son accord avec la majorité passe de 84,9 % à 89,1 %, au-dessus de l'accord entre
>   annotateurs.
> - Sur la grille, les verdicts ne bougent pas au-delà du bruit, mais l'alternative
>   proposée est nettement plus souvent la bonne.
> - **En cascade** (`json` partout, `explore_skills` seulement quand `json` rejette, soit
>   13 à 20 % des lignes, +1 s par ligne en moyenne) : 91,3 % d'accord avec la majorité,
>   35 verdicts corrigés pour 0 cassé. Les rejets à tort sont divisés par deux, au prix de
>   6 à 8 points de rappel sur la grille.
> - Les skills sont des brouillons, à faire valider. Ils sont sur
>   `s3://projet-ape/guidelines/skills/naf2008/`.
> - Passer de 8 à 14 skills ne change rien de mesurable. `explore_skills` rejoué à
>   l'identique change autant de verdicts (4,6 %) que le passage à 14 skills, et casse
>   autant de verdicts hors des domaines visés (24 contre 26). Signaler dans le message
>   les skills qui citent le code jugé ne change rien non plus. On garde les 8 ; la
>   suite est la validation des skills, pas leur nombre.
>
> **Mise à jour du 4 décembre au soir (section 00).**
> - Le gain des fiches **ne se confirme pas** sur un second tirage disjoint de 300 paires :
>   11 corrigés pour 11 cassés, soit autant que le bruit. Pas de fiches en production sous
>   cette forme.
> - Près de la moitié des erreurs que le modèle laisse passer sont des codes dont il doute
>   lui-même, mais que la règle du bénéfice du doute lui fait accepter. Environ un tiers des
>   autres sont des étiquettes humaines discutables ou fausses.
> - Une règle de décision plus stricte rattrape ces doutes sur la grille. Sur la triple
>   annotation, elle casse 39 verdicts pour 3 corrigés. C'est un réglage pour la relecture,
>   pas pour l'acceptation ; pour ce tri, le score continu fait mieux.
>
> Les points 2 et 4 ci-dessous et la recommandation de la section 0 sont remplacés par
> ceux de la section 00.

Deux campagnes :
- **3 décembre, `qwen3-6-35b-moe`** : modes complets, fiches et triple annotation
  partiels. Le modèle a ensuite été retiré de l'endpoint (sections 2 à 4).
- **4 décembre, `qwen4-35b-moe`** : tout complet, avec un placebo et un témoin de bruit
  (section 0). **C'est sur ce modèle qu'il faut décider.**

Sur `qwen4-35b-moe` :

1. **Le changement de modèle pèse plus que tout le reste.**
   - qwen4 est **10 fois plus rapide** : 4,3 s par appel contre 42,7 s.
   - Il est bien **moins sévère** : rejets à tort 8,3 % contre 17,6 %, mais rappel des
     erreurs 40 % contre 56 %.
   - Sur la triple annotation, il est d'accord avec un annotateur dans 81,5 % des cas, contre
     83,9 % entre deux annotateurs : il est presque au plafond humain (74,8 % avec qwen3-6).
   - Son bruit d'un run à l'autre est d'environ **5 %** des verdicts (`json_rep`), contre
     9-10 % pour qwen3-6.
2. **Les fiches apportent un peu, et c'est bien leur contenu qui compte.**
   - Indexées par passage (`passage_full`), elles donnent 18 corrigés pour 9 cassés sur
     300 paires. Le rappel monte de 40 % à 46 % et les rejets à tort baissent de 8,3 % à 6,0 %.
   - Le placebo (une fiche sans rapport, montrée aux mêmes paires) fait 9 contre 6, comme le
     bruit (`json_rep`, 9 contre 6).
   - Sur la triple annotation, les vraies fiches font +3 à +5 net et le placebo −5 ; l'effet
     reste faible.
   - Aucun test isolé n'est significatif au seuil de 5 % ; c'est la cohérence d'ensemble qui
     plaide pour un effet réel. Toutes les variantes par passage sont positives, et le seuil
     de 0,65 nettoie les cassés (14 contre 5).
   - **La présentation neutre** ne tient plus sur ce modèle : l'effet vu la veille sur
     qwen3-6 venait d'un run partiel.
3. **`tool_verdict` et `second_pass` ne servent plus.**
   - qwen4 lit des notices dans 62 % des cas en `tool_verdict`, sans aucun gain (14 contre
     16), pour un temps de calcul presque doublé.
   - `second_pass` casse plus qu'il ne corrige sur la triple annotation (9 contre 19).
4. **Limites qui restent :**
   - le modèle laisse passer 9 des 12 codes que tous les annotateurs rejettent ;
   - il accepte 81 % des cas litigieux, quelle que soit la part d'annotateurs qui les valident ;
   - sur les codes FASTTEXT, l'écart s'est réduit sans disparaître : 78 % des codes validés
     par tous sont acceptés, contre 96 % pour les codes AUTO.
5. **Correctif nécessaire pour passer à qwen4.** qwen4 appelle `get_notices` en boucle
   malgré la sortie structurée, et le vérificateur par défaut plantait (`MaxTurnsExceeded`).
   `tool_choice="none"` en modes `json` et `second_pass` rétablit le comportement attendu
   (commit c498064).

## 0000. Toute la population : 6 732 paires, avec intervalles de confiance (9 décembre)

**Pourquoi.** Les tirages de 300 paires ne comptent qu'une centaine d'erreurs chacun, et
leurs écarts n'avaient pas d'intervalle de confiance. La partie découverte (70 % des
libellés) n'avait servi qu'à tirer les conventions candidates, qu'aucune variante ne lit :
les fiches et les skills viennent des consignes SIRENE et des notices. Elle peut donc
servir à mesurer `explore_skills`.

**Protocole.**
- `json` et `explore_skills` sur les 6 732 paires de la campagne 2024 : 1 359 erreurs,
  4 344 codes justes, 1 029 serrés (strates du run de référence). Pas de tirage, poids 1.
- Les deux cascades sont rejouées sans appel depuis ces deux runs : `cascade_rejet`
  reprend 13,6 % des lignes, `cascade_serre` 40 %.
- Écarts entre variantes : bootstrap apparié, stratifié, 2 000 tirages, intervalle à
  95 %. Il couvre l'incertitude due au choix des paires, pas le bruit d'un run à l'autre
  (4,6 % des verdicts changent quand on rejoue `explore_skills`, section 000).
- Vérité exacte : un seul code humain par paire, dont une partie est discutable
  (section 00).
- `qwen4-35b-moe`, commit 32238c0 ; 13 381 appels, aucun abandon, environ 2 h 30 à une
  concurrence de 8.

**Résultats (6 732 paires)**

| Variante | Rappel des erreurs | Rejets à tort | Codes signalés | Précision des signalements | Alternative = humain | Verdicts justes | Durée |
|---|---|---|---|---|---|---|---|
| json | 32,7 % | 7,7 % | 13,6 % | 56,9 % | 45,5 % | 78,2 % | 3,5 s |
| explore_skills | 35,0 % | 5,6 % | 12,6 % | 66,0 % | 55,5 % | 80,3 % | 7,2 s |
| **cascade_rejet** | 26,1 % | **3,8 %** | 9,1 % | **68,2 %** | 54,2 % | 79,6 % | **4,6 s** |
| cascade_serre | 33,1 % | 5,2 % | 11,8 % | 66,3 % | 53,8 % | 80,2 % | 7,0 s |

**Écarts, intervalle à 95 %** (en points)

| Comparaison | Rappel des erreurs | Rejets à tort | Précision des signalements | Verdicts justes |
|---|---|---|---|---|
| explore_skills − json | +2,4 [+0,4 ; +4,2] | −2,1 [−2,7 ; −1,5] | +9,1 [+6,5 ; +11,7] | +2,1 [+1,5 ; +2,8] |
| cascade_rejet − json | −6,5 [−7,8 ; −5,4] | −3,9 [−4,4 ; −3,4] | +11,3 [+8,9 ; +13,7] | +1,4 [+0,9 ; +1,9] |
| **cascade_rejet − explore_skills** | **−8,9 [−10,4 ; −7,5]** | **−1,8 [−2,2 ; −1,5]** | +2,3 [+0,3 ; +4,2] | −0,7 [−1,1 ; −0,3] |
| cascade_serre − explore_skills | −1,9 [−2,6 ; −1,3] | −0,4 [−0,6 ; −0,2] | +0,3 [−0,5 ; +1,2] | −0,2 [−0,4 ; 0,0] |

**Lecture**

- **`explore_skills` est meilleur que `json` partout.** Les quatre écarts sont nets. Le
  gain porte surtout sur les rejets à tort et la précision des signalements ; le rappel
  ne gagne que 2,4 points. Quand il rejette à raison, son alternative est le code humain
  une fois sur deux (55,5 %, contre 45,5 % pour `json`).
- **Le coût de la cascade par rapport à `explore_skills` seul est confirmé.**
  - Rappel : −8,9 points [−10,4 ; −7,5], soit 142 erreurs que `explore_skills` attrape
    et que la cascade laisse passer, parce que `json` les accepte et qu'elles ne sont
    jamais reprises.
  - En échange : 94 rejets à tort de moins (−1,8 point), des signalements un peu plus
    précis (+2,3 points), et 2,6 s de moins par ligne.
  - Sur l'étiquette unique, la cascade donne un peu moins de verdicts justes (−0,7 point).
    Sur la triple annotation, elle s'accordait mieux avec la majorité (91,3 % contre
    89,1 %, section 000) : les rejets qu'elle lève portent souvent sur des étiquettes
    discutables.
- **`cascade_serre` ne vaut pas mieux qu'`explore_skills` seul** : elle reprend 40 % des
  lignes, coûte presque autant (7,0 s) et perd un peu de rappel.
- **Les tirages de 300 paires donnaient le bon ordre de grandeur.** Sur la partie mise de
  côté, le rappel de `json` est de 37,2 %, entre ceux des deux tirages (40,3 % et
  36,5 %) ; la perte de rappel de la cascade y est de 7,7 points [−10,1 ; −5,4], contre
  7 à 9 points mesurés sur les tirages.

**Partie découverte et partie mise de côté**

| Variante | Partie | Paires | Rappel des erreurs | Rejets à tort | Précision des signalements | Verdicts justes |
|---|---|---|---|---|---|---|
| reference | mise de côté | 1 970 | 52,1 % | 15,8 % | 50,7 % | 76,6 % |
| reference | découverte | 4 762 | 50,5 % | 16,9 % | 48,0 % | 75,3 % |
| json | mise de côté | 1 970 | 37,2 % | 7,7 % | 60,2 % | 79,2 % |
| json | découverte | 4 762 | 30,8 % | 7,7 % | 55,4 % | 77,8 % |
| explore_skills | mise de côté | 1 970 | 36,3 % | 5,0 % | 69,4 % | 81,1 % |
| explore_skills | découverte | 4 762 | 34,5 % | 5,9 % | 64,6 % | 80,0 % |
| cascade_rejet | mise de côté | 1 970 | 28,6 % | 3,4 % | 72,4 % | 80,5 % |
| cascade_rejet | découverte | 4 762 | 25,1 % | 3,9 % | 66,4 % | 79,3 % |

- Toutes les variantes font un peu moins bien sur la découverte, y compris `json` et le
  run de référence, qui ne lisent aucun skill. L'écart vient donc des paires, pas des
  skills. Si les skills avaient été écrits en regardant la découverte, `explore_skills`
  y ferait mieux.
- Le gain d'`explore_skills` sur `json` est du même ordre dans les deux parties :
  verdicts justes +1,8 point [+0,6 ; +3,1] sur la mise de côté, +2,3 [+1,5 ; +3,1] sur la
  découverte. Le rappel ne gagne que sur la découverte (+3,7 contre −0,9), mais les
  intervalles se recouvrent.
- La partie découverte peut donc servir à évaluer les variantes qui ne lisent pas les
  conventions candidates. Elle reste réservée aux conventions elles-mêmes, qui devront
  être mesurées sur la partie mise de côté.

### Réglage du déclencheur de la cascade (9 décembre)

Avec les verdicts de `json` et d'`explore_skills` sur les 6 732 paires, n'importe quelle
règle de reprise se rejoue sans appel (sous-commande `cascade-sweep`). Deux familles :
- `p<s` : `json` rejette, ou accepte avec un `p_match` sous s. `p_match` est quasi
  binaire (médiane 0,99999 parmi les codes acceptés), d'où des seuils en échelle log ;
- `ecart<g` : `json` rejette, ou accepte avec un écart de scores (code jugé −
  alternative) sous g. `ecart<20` est `cascade_serre`.

| Déclencheur | Reprises | Durée | Rappel des erreurs | Rejets à tort | Précision des signalements | Rappel − explore_skills | Rejets à tort − explore_skills |
|---|---|---|---|---|---|---|---|
| json seul | 0 % | 3,5 s | 32,7 % | 7,7 % | 56,9 % | −2,4 [−4,3 ; −0,5] | +2,1 [+1,4 ; +2,7] |
| rejet (`cascade_rejet`) | 13,6 % | 4,6 s | 26,1 % | 3,8 % | 68,2 % | −8,9 [−10,2 ; −7,5] | −1,8 [−2,2 ; −1,5] |
| p<0,9 | 16,2 % | 4,9 s | 28,1 % | 4,3 % | 67,2 % | −7,0 [−8,2 ; −5,7] | −1,3 [−1,7 ; −1,1] |
| **p<0,99** | **19,9 %** | **5,3 s** | **30,5 %** | **4,7 %** | **66,7 %** | **−4,5 [−5,4 ; −3,5]** | **−0,9 [−1,1 ; −0,6]** |
| p<0,999 | 25,0 % | 5,7 s | 31,7 % | 4,9 % | 66,5 % | −3,4 [−4,3 ; −2,5] | −0,7 [−0,9 ; −0,4] |
| p<0,9999 | 34,3 % | 6,5 s | 32,4 % | 5,2 % | 66,0 % | −2,6 [−3,4 ; −1,9] | −0,4 [−0,6 ; −0,3] |
| p<0,99999 | 58,1 % | 8,2 s | 34,2 % | 5,5 % | 66,1 % | −0,8 [−1,3 ; −0,4] | −0,2 [−0,3 ; −0,1] |
| ecart<0 | 26,0 % | 5,8 s | 31,7 % | 5,0 % | 66,4 % | −3,4 [−4,2 ; −2,5] | −0,6 [−0,8 ; −0,4] |
| ecart<10 | 33,6 % | 6,4 s | 32,5 % | 5,2 % | 66,2 % | −2,5 [−3,3 ; −1,7] | −0,4 [−0,6 ; −0,3] |
| ecart<20 (`cascade_serre`) | 40,2 % | 7,0 s | 33,1 % | 5,2 % | 66,3 % | −1,9 [−2,6 ; −1,3] | −0,4 [−0,6 ; −0,2] |
| ecart<40 | 59,6 % | 8,3 s | 33,9 % | 5,5 % | 65,8 % | −1,1 [−1,7 ; −0,6] | −0,1 [−0,3 ; 0,0] |
| explore_skills seul | 100 % | 7,2 s | 35,0 % | 5,6 % | 66,0 % | — | — |

Écarts en points, intervalle à 95 % (bootstrap apparié, 1 000 tirages). Les autres
seuils sont dans `cascade_sweep.md`, à côté du run.

- **Un déclencheur un peu plus large récupère la moitié du rappel perdu pour 0,7 s.**
  Avec `p<0,99`, la cascade reprend 20 % des lignes au lieu de 14 %. Elle ne perd plus
  que 4,5 points de rappel face à `explore_skills` seul, au lieu de 8,9, pour 5,3 s par
  ligne au lieu de 4,6 s.
- **La contrepartie est de 0,9 point de rejets à tort en plus** (4,7 % au lieu de 3,8 %).
  C'est encore moins qu'`explore_skills` seul (5,6 %) et que `json` seul (7,7 %). La
  précision des signalements reste à 66-68 % sur toute la plage.
- **`p_match` et l'écart de scores trient aussi bien l'un que l'autre** : à taux de
  reprise égal, les résultats sont les mêmes (`p<0,999` et `ecart<0`, `p<0,9999` et
  `ecart<10`). `p_match` permet seulement des réglages plus fins aux faibles taux.
- **Au-delà d'environ 35 % de reprises, la cascade ne sert plus à rien** : elle coûte
  autant ou plus qu'`explore_skills` seul, puisque chaque ligne reprise paie les deux
  appels, et elle reste en dessous en rappel.

**Recommandation mise à jour.**
- Pour un tri à relire, où chaque signalement coûte du temps d'expert : `cascade_rejet`,
  qui a le moins de rejets à tort (3,8 %).
- **Comme réglage par défaut : la cascade avec `p<0,99`.** Elle tient à moins de 5 points
  de rappel d'`explore_skills` seul, avec moins de rejets à tort, pour 5,3 s par ligne
  au lieu de 7,2 s.
- Pour attraper le plus d'erreurs : `explore_skills` seul.
- `p<0,99` est choisi sur ces mêmes paires : c'est un réglage, pas une mesure
  indépendante. La triple annotation sert de contrôle (ci-dessous).

**Contrôle sur la triple annotation (600 tâches).** Le même balayage, rejoué sans appel
depuis les verdicts `json` et `explore_skills` de la section 000 (reprises non
pondérées) :

| Déclencheur | Reprises | Durée | Accord majorité | Accord modèle-annotateur | Unanime faux acceptés |
|---|---|---|---|---|---|
| json seul | 0 % | 3,7 s | 84,9 % | 81,2 % | 10 / 12 |
| rejet (`cascade_rejet`) | 11,8 % | 4,7 s | 91,3 % | 86,5 % | 10 / 12 |
| **p<0,99** | **18,2 %** | **5,2 s** | **90,4 %** | **85,7 %** | **8 / 12** |
| p<0,999 | 22,2 % | 5,6 s | 90,0 % | 85,4 % | 8 / 12 |
| ecart<20 (`cascade_serre`) | 32,0 % | 6,4 s | 90,0 % | 85,5 % | 7 / 12 |
| explore_skills seul | 100 % | 6,8 s | 89,1 % | 84,6 % | 7 / 12 |

- Face à la majorité des annotateurs, `p<0,99` reste au-dessus d'`explore_skills` seul
  (+1,3 point) et un peu sous `rejet` (−0,9 point). Sur 600 tâches, ces écarts sont de
  l'ordre du bruit d'un run à l'autre (section 000).
- Il accepte 2 codes unanimement faux de moins que `rejet`, sur 12 : c'est le rappel
  regagné, sur un effectif trop petit pour conclure seul.
- Le seuil tient donc sur la vérité terrain la plus solide : il ne dégrade pas l'accord
  avec les annotateurs, et il regagne du rappel sur l'étiquette unique.

### Vérification hors échantillon : le reste de la campagne 2024 (9 décembre)

**Pourquoi.** Le seuil `p<0,99` a été choisi sur les 6 732 paires du test. La campagne
d'annotation 2024 compte d'autres liasses annotées, qui n'ont jamais servi : elles disent
si les conclusions tiennent ailleurs.

**Le jeu.**
- Liasses annotées dans Label Studio hors du test (`prepare_naf2008_pairs --rest`), code
  humain lu dans l'annotation. Une seule annotation par liasse, comme dans le test.
- Les libellés qui figurent aussi dans le test sont écartés, comme les annotations
  annulées et les 117 liasses aux codes humains divergents : 4 125 liasses, 4 026 paires
  dont les codes sont dans le graphe.
- **Ce n'est pas un tirage au hasard comme le test.** Le taux d'erreur de la production y
  est de 34 %, contre 20 % dans le test. Les liasses viennent surtout de deux lots presque
  absents du test, et une partie est restée « en cours » dans Label Studio, donc peut-être
  pas relue. Les niveaux absolus ne se comparent pas à ceux du test ; les écarts entre
  variantes, si.
- Pas de run de référence sur ces paires : strates sur le seul code humain (1 384
  erreurs, 2 642 codes justes), sans strate `serre`.
- `qwen4-35b-moe`, commit e67b451 ; 8 030 appels, aucun abandon.

| Variante | Reprises | Durée | Rappel des erreurs | Rejets à tort | Précision des signalements | Verdicts justes |
|---|---|---|---|---|---|---|
| json | 0 % | 4,0 s | 26,2 % | 8,3 % | 62,5 % | 69,2 % |
| explore_skills | 100 % | 8,0 s | 29,2 % | 6,4 % | 70,5 % | 71,5 % |
| rejet (`cascade_rejet`) | 14,4 % | 5,2 s | 21,6 % | 4,4 % | 72,2 % | 70,2 % |
| **p<0,99** | **20,3 %** | **5,8 s** | **24,4 %** | **5,1 %** | **71,5 %** | **70,7 %** |
| p<0,999 | 25,5 % | 6,4 s | 25,7 % | 5,3 % | 71,8 % | 71,0 % |
| ecart<20 (`cascade_serre`) | 42,1 % | 7,9 s | 27,5 % | 5,7 % | 71,6 % | 71,3 % |

**Les écarts du test se retrouvent** (en points, intervalle à 95 %) :

| Écart | Test (6 732 paires) | Reste de la campagne (4 026 paires) |
|---|---|---|
| explore_skills − json, verdicts justes | +2,1 [+1,5 ; +2,8] | +2,2 [+1,4 ; +3,1] |
| explore_skills − json, précision des signalements | +9,1 [+6,5 ; +11,7] | +8,0 [+5,0 ; +11,3] |
| rejet − explore_skills, rappel | −8,9 [−10,4 ; −7,5] | −7,6 [−9,0 ; −6,3] |
| rejet − explore_skills, rejets à tort | −1,8 [−2,2 ; −1,5] | −2,0 [−2,6 ; −1,5] |
| p<0,99 − explore_skills, rappel | −4,5 [−5,4 ; −3,5] | −4,8 [−5,9 ; −3,7] |
| p<0,99 − explore_skills, rejets à tort | −0,9 [−1,1 ; −0,6] | −1,3 [−1,7 ; −0,9] |

- **`explore_skills` reste meilleur que `json`** sur tous les critères, avec des écarts du
  même ordre que sur le test.
- **Le coût de `cascade_rejet` se confirme** : 7,6 points de rappel en moins face à
  `explore_skills` seul, soit 105 erreurs laissées passer, pour 54 rejets à tort évités.
- **`p<0,99` garde son avantage** : la perte de rappel face à `explore_skills` passe de
  7,6 à 4,8 points, pour 0,6 s de plus par ligne et 0,7 point de rejets à tort en plus.
  Le gain est un peu plus petit que sur le test (2,8 points regagnés au lieu de 4,4), ce
  qu'on attend d'un seuil choisi sur le test, mais il reste net.
- **`p_match` et l'écart de scores trient toujours aussi bien l'un que l'autre**, à taux de
  reprise égal (`p<0,999` et `ecart<0` : mêmes résultats).
- Le rappel est plus bas partout que sur le test (26 à 29 % au lieu de 33 à 35 %) : ces
  lots contiennent plus d'erreurs, et sans doute des cas plus difficiles. Les durées sont
  aussi un peu plus longues (4,0 s pour `json` au lieu de 3,5 s), sans doute à cause de la
  charge de l'endpoint.

**Conclusion.** Les recommandations de la section 0000 tiennent hors de l'échantillon où
elles ont été réglées : la cascade avec `p<0,99` par défaut, `cascade_rejet` pour le moins
de signalements inutiles, `explore_skills` seul pour le plus de rappel.

## 000. Mode `explore` : navigation dans les notices, consignes et skills (5 décembre)

Le MatchVerifier rend son verdict par un outil, après jusqu'à 7 tours de lecture
(commit 2409363). Ses outils :

| Outil | Rôle |
|---|---|
| `chercher_notices` | Recherche par mots, exclusions comprises, et par sens. |
| `get_notices` | Lecture complète des notices. |
| `codes_voisins` | Classe parente et sous-classes sœurs du code. |
| `chercher_consignes` | Passages des fiches SIRENE (variantes `_fiches` et `_skills`). |
| `charger_skill` | Méthode de codage d'un type de cas (variante `_skills`). |

**Les 8 skills** ont été écrits à partir des fiches SIRENE.
- Thèmes : activité principale ; immobilier et location ; commerce, intermédiaires et vente
  en ligne ; santé et bien-être ; conseil, informatique et expertise ; sociétés, holdings et
  professions libérales ; arts, spectacle et création ; services à la personne et bâtiment.
- Chaque règle cite sa fiche ou sa notice.
- Chaque skill finit par une section « Points à valider », qui relève les contradictions
  entre fiches et notices.
- **Ce sont des brouillons, à faire valider par un expert de la codification APE.**
- Comme les fiches, ils sont internes : ils sont dans `data/guidelines/naf2008/skills/`,
  hors dépôt.

### Usage des outils (grille, 2 × 300 paires)

- Le modèle lit dans toutes les lignes, avec 1,8 à 2,5 appels par ligne, le plus souvent en
  un seul tour d'appels parallèles.
- `get_notices` est appelé dans 64 à 98 % des lignes et `chercher_notices` dans 41 à 75 %.
  `codes_voisins` n'est presque jamais utilisé (1 à 9 %).
- Quand les consignes sont disponibles, il les cherche dans 79 à 103 % des lignes.
- Il charge un skill dans 52 à 56 % des lignes, en tête `immobilier-location` et
  `activite-principale`.
- Durée : 7 à 9 s par ligne, contre 4 s en `json`.

### Triple annotation (600 tâches) : le gain est net

`json` et `json_rep` ont été relancés dans le même run.

| Variante | Accord majorité | Accord modèle-annotateur | Codes FASTTEXT : accord majorité | Corrigés | Cassés |
|---|---|---|---|---|---|
| json | 84,9 % | 81,2 % | 71,6 % | — | — |
| json_rep (bruit) | 84,8 % | 81,3 % | 71,6 % | 13 | 14 |
| explore | 84,0 % | 80,3 % | 70,1 % | 17 | 22 |
| explore_fiches | 87,3 % | 83,4 % | 73,7 % | 31 | 18 |
| **explore_skills** | **89,1 %** | **84,6 %** | **78,4 %** | **38** | **15** |

L'accord moyen entre deux annotateurs est de 83,9 %.

- **Effet net.** `explore_skills` est le premier réglage à dépasser nettement le bruit :
  38 verdicts corrigés pour 15 cassés, contre 13 pour 14 au rejeu. Le test de signe donne
  p ≈ 0,002.
- **Au niveau humain.** Le modèle est désormais plus souvent d'accord avec un annotateur
  que deux annotateurs entre eux.
- **D'où vient le gain.** Il porte surtout sur les rejets à tort : 35 des 38 corrections
  sont des codes validés par les annotateurs, que `json` rejetait. Les codes validés à
  l'unanimité sont acceptés à 93,8 %, contre 90,4 % en `json`.
- **Codes que tous les annotateurs rejettent.** Le modèle en accepte moins : 7 sur 12,
  contre 10 sur 12.
- **Codes FASTTEXT.** L'accord avec la majorité gagne 7 points.
- **Rôle des skills.** 26 corrections sur 38 surviennent après chargement d'un skill, dont
  15 avec `services-personne-batiment`. Sur les 15 verdicts cassés, 4 surviennent après
  `sante-bien-etre`.
- **La navigation seule (`explore`) ne fait rien.** Ce sont les consignes, et plus encore
  les skills, qui comptent.

### Grille (2 × 300 paires, étiquette unique) : verdicts au niveau du bruit, meilleure alternative

| Tirage | Variante | Rappel des erreurs | Rejets à tort | Alternative = code humain (erreurs détectées) | Corrigés / cassés |
|---|---|---|---|---|---|
| 1 | json | 40,3 % | 8,3 % | 43,7 % | — |
| 1 | json_rep | 41,0 % | 6,6 % | 42,5 % | 9 / 6 |
| 1 | explore_skills | 41,0 % | 6,4 % | 57,5 % | 15 / 11 |
| 2 | json | 36,5 % | 4,0 % | 49,5 % | — |
| 2 | json_rep | 42,6 % | 6,2 % | 50,6 % | 11 / 6 |
| 2 | explore_skills | 37,6 % | 3,5 % | 66,5 % | 15 / 12 |

- **Verdicts.** Ils ne bougent pas au-delà du bruit sur la grille. Les rejets à tort
  baissent un peu, dans le même sens que sur la triple annotation.
- **Rappel.** Il ne monte pas : les erreurs que le modèle accepte avec assurance (famille
  B, en partie des étiquettes discutables) ne sont pas touchées.
- **Alternative proposée.** Quand le modèle rejette, le code qu'il propose est plus souvent
  le bon, de +10 à +23 points. En apparié, sur les erreurs rejetées à la fois par `json`
  et par la variante, l'alternative devient juste ou fausse :

  | Variante | Devient juste | Devient fausse |
  |---|---|---|
  | explore | 10 | 1 |
  | explore_fiches | 7 | 1 |
  | explore_skills | 9 | 3 |
  | json_rep (bruit) | 1 | 2 |

### Cascade : `json` partout, `explore_skills` en reprise (5 décembre)

`CascadeVerifier` (commit 8977abc) appelle `json`, puis passe la main à `explore_skills`
selon l'un de deux déclencheurs :
- `rejet` : `json` rejette le code ;
- `serre` : `json` rejette, ou accepte avec moins de 20 points d'écart entre le code jugé
  et l'alternative.

Les chiffres ci-dessous sont rejoués sans appel à partir des verdicts `json` et
`explore_skills` déjà calculés (sous-commande `cascade`). C'est exact, puisque `json` ne
voit jamais la suite. La durée cumule les deux appels quand la ligne est reprise.

**Triple annotation (600 tâches)**

| Variante | Reprises | Durée | Accord majorité | Accord modèle-annotateur | Unanime ok acceptés | Unanime faux acceptés | FASTTEXT : accord majorité | Corrigés / cassés |
|---|---|---|---|---|---|---|---|---|
| json | — | 3,7 s | 84,9 % | 81,2 % | 90,4 % | 10 / 12 | 71,6 % | — |
| json_rep (bruit) | — | 3,7 s | 84,8 % | 81,3 % | 90,4 % | 9 / 12 | 71,6 % | 13 / 14 |
| explore_skills | 100 % | 6,8 s | 89,1 % | 84,6 % | 93,8 % | 7 / 12 | 78,4 % | 38 / 15 |
| **cascade_rejet** | **13 %** | **4,7 s** | **91,3 %** | **86,5 %** | **96,8 %** | 10 / 12 | **84,5 %** | **35 / 0** |
| cascade_serre | 34 % | 6,4 s | 90,0 % | 85,5 % | 94,9 % | 7 / 12 | 80,9 % | 38 / 10 |

**Grille (2 × 300 paires, étiquette unique, métriques pondérées)**

| Tirage | Variante | Reprises | Durée | Rappel des erreurs | Rejets à tort | Codes signalés | Précision des signalements |
|---|---|---|---|---|---|---|---|
| 1 | json | — | 4,3 s | 40,3 % | 8,3 % | 15,7 % | 59,4 % |
| 1 | explore_skills | 100 % | 8,8 s | 41,0 % | 6,4 % | 14,4 % | 65,8 % |
| 1 | cascade_rejet | 20 % | 6,2 s | 34,1 % | 4,3 % | 11,2 % | 70,3 % |
| 1 | cascade_serre | 56 % | 9,8 s | 41,0 % | 6,4 % | 14,4 % | 65,8 % |
| 2 | json | — | 3,5 s | 36,5 % | 4,0 % | 11,6 % | 74,0 % |
| 2 | explore_skills | 100 % | 8,3 s | 37,6 % | 3,5 % | 11,6 % | 76,6 % |
| 2 | cascade_rejet | 17 % | 5,0 s | 28,3 % | 1,9 % | 8,1 % | 82,3 % |
| 2 | cascade_serre | 54 % | 8,7 s | 34,1 % | 3,5 % | 10,7 % | 74,9 % |

**Lecture**

- **`cascade_rejet` est un « second avis avant de signaler ».**
  - Il ne peut que lever des rejets de `json`, jamais en créer.
  - Sur la triple annotation, les 35 rejets qu'il lève vont tous vers des codes que la
    majorité des annotateurs valide, sans aucun cassé. Il atteint 91,3 % d'accord avec la
    majorité, pour 1 s de plus par ligne en moyenne.
  - Sur la grille, il divise par deux les rejets à tort et rend les signalements plus
    précis (70 % et 82 %, contre 59 % et 74 %).
  - En contrepartie, il réaccepte une partie des erreurs que `json` attrapait : le rappel
    perd 6 à 8 points.
  - Une partie de ces « erreurs » de la grille sont des étiquettes discutables (famille B,
    section 00). Seule une relecture dira combien.
- **Le coût de `cascade_rejet` par rapport à `explore_skills` seul porte sur le rappel.**
  - Confirmé sur les 6 732 paires (section 0000) : −8,9 points de rappel [−10,4 ; −7,5].
  - Les codes faux que `json` accepte ne sont jamais relus par `explore_skills`, qui en
    aurait rejeté une partie. C'est le prix de la cascade, en plus des erreurs que
    `explore_skills` réaccepte et qu'il réaccepterait aussi seul.
  - Sur la grille, le rappel passe de 41,0 % à 34,1 % (tirage 1) et de 37,6 % à 28,3 %
    (tirage 2) : 7 à 9 points perdus. L'écart va dans le même sens sur les deux tirages
    et dépasse le bruit d'`explore_skills` rejoué.
  - Sur la triple annotation, la cascade accepte 10 des 12 codes jugés faux par les trois
    annotateurs, contre 7 pour `explore_skills` seul : 3 de plus, sur un effectif trop
    petit pour conclure.
  - En échange, par rapport à `explore_skills` seul :
    - rejets à tort : 4,3 % au lieu de 6,4 % (tirage 1), 1,9 % au lieu de 3,5 % (tirage 2) ;
    - précision des signalements : 70 % au lieu de 66 %, 82 % au lieu de 77 % ;
    - accord avec la majorité sur la triple annotation : 91,3 % au lieu de 89,1 % ;
    - durée : 4,7 s par ligne au lieu de 6,8 s.
- **`cascade_serre` ne fait pas mieux que `explore_skills` seul.** Il reprend plus de la
  moitié des lignes de la grille, si bien qu'il coûte autant, voire plus, pour des
  résultats équivalents.
- **Le choix dépend de l'usage :**
  - limiter les relectures inutiles et suivre le jugement des annotateurs :
    `cascade_rejet` ;
  - attraper le plus d'erreurs possible : `explore_skills` seul (ou `cascade_serre`).

### 14 skills au lieu de 8 : pas de gain net (5 décembre)

Le second jeu (`explore_skills_v2`) ajoute 6 skills ciblés sur les domaines où la cascade
reprenait des lignes sans charger de skill :
- restauration et hébergement ;
- sport, loisirs et événementiel ;
- transport et logistique ;
- automobile et cycles ;
- commerce de détail spécialisé ;
- enseignement et formation.

Il élargit aussi la description de `sante-bien-etre` aux codes 86.90F, 96.02B, 96.04Z et
96.09Z. Le jeu de 8 skills reste en place, inchangé.
- Le second jeu est sur `s3://projet-ape/guidelines/skills/naf2008_v2/` et en local dans
  `data/guidelines/naf2008/skills_v2/`.
- Les verdicts `json`, `json_rep` et `explore_skills` sont repris des runs précédents.

| Jeu de données | Variante | Accord majorité / Rappel des erreurs | Rejets à tort | Corrigés / cassés par rapport à `json` | Durée |
|---|---|---|---|---|---|
| Triple annotation | explore_skills (8) | 89,1 % | — | 38 / 15 | 6,8 s |
| Triple annotation | explore_skills_v2 (14) | 88,0 % | — | 38 / 21 | 8,2 s |
| Triple annotation | cascade_rejet (8) | 91,3 % | — | 35 / 0 | 4,7 s |
| Triple annotation | cascade_rejet_v2 (14) | 90,9 % | — | 35 / 2 | 4,8 s |
| Grille, tirage 1 | explore_skills (8) | 41,0 % | 6,4 % | 15 / 11 | 8,8 s |
| Grille, tirage 1 | explore_skills_v2 (14) | 41,0 % | 5,8 % | 15 / 11 | 10,3 s |
| Grille, tirage 2 | explore_skills (8) | 37,6 % | 3,5 % | 15 / 12 | 8,3 s |
| Grille, tirage 2 | explore_skills_v2 (14) | 35,9 % | 3,7 % | 16 / 16 | 10,4 s |

**Comparaison appariée de v2 contre v1**, sur les trois jeux de données réunis, sur les
verdicts qui changent :

| Domaines | Verdicts corrigés | Verdicts cassés |
|---|---|---|
| Domaines visés (56, 93, 47, 49, 52, 45, 85, 55) | 12 | 4 |
| Autres domaines | 9 | 26 |

- **Dans les domaines visés, v2 aide**, et la moitié des corrections suivent le
  chargement d'un nouveau skill.
- **Ailleurs, v2 dégrade, de façon diffuse.** Dans 11 des 26 verdicts cassés, le modèle n'a
  chargé aucun skill, et aucun skill ne concentre les autres. La liste plus longue de
  skills semble perturber le jugement sur les autres libellés, à moins que ce ne soit le
  bruit propre du mode `explore`, qui n'a pas encore été mesuré.
- **Chaque ligne coûte environ 1,5 s de plus.**

**Décision :** garder le jeu de 8 skills par défaut. La sous-section suivante mesure le
bruit d'`explore_skills` rejoué : l'écart de v2 en fait partie.

### Bruit du mode `explore`, et skills signalés dans le message (5 décembre, soir)

Deux variantes complètent la comparaison précédente :
- `explore_skills_rep` : `explore_skills` rejoué, même prompt, même modèle, pour mesurer
  le bruit d'un run à l'autre ;
- `explore_skills_v2_hint` : le jeu de 14 skills, et le message signale les skills dont
  la liste de codes contient le code jugé (88 à 90 % des lignes en ont au moins un).
  C'est un test de l'hypothèse selon laquelle la liste plus longue gêne le repérage.

| Jeu de données | explore_skills (8) | rejoué (8) | v2 (14) | v2 signalé (14) |
|---|---|---|---|---|
| Triple annotation : accord majorité | 89,1 % | 88,4 % | 88,0 % | 88,0 % |
| Triple annotation : corrigés / cassés vs `json` | 38 / 15 | 34 / 15 | 38 / 21 | 35 / 18 |
| Triple annotation, cascade_rejet : accord majorité | 91,3 % | — | 90,9 % | 90,7 % |
| Tirage 1 : rappel des erreurs / rejets à tort | 41,0 % / 6,4 % | 43,1 % / 7,4 % | 41,0 % / 5,8 % | 42,6 % / 4,3 % |
| Tirage 2 : rappel des erreurs / rejets à tort | 37,6 % / 3,5 % | 37,7 % / 3,7 % | 35,9 % / 3,7 % | 40,3 % / 4,4 % |
| Durée par ligne (triple) | 6,8 s | 8,4 s | 8,2 s | 7,1 s |

**Comparaison appariée contre `explore_skills`**, trois jeux de données réunis
(1 105 lignes), verdicts corrigés / cassés :

| Variante | Domaines visés | Autres domaines |
|---|---|---|
| rejoué (bruit) | 5 / 3 | 18 / 24 |
| v2 (14 skills) | 12 / 4 | 9 / 26 |
| v2 signalé | 9 / 4 | 20 / 23 |

- **Le bruit d'`explore` est celui de `json`** : 4,6 % des verdicts changent d'un run à
  l'autre (51 sur 1 105, contre 61 sur 1 370 pour `json`). Le gain d'`explore_skills`
  sur `json` se reproduit (34 corrigés pour 15 cassés).
- **Les 26 verdicts cassés par v2 hors des domaines visés sont du bruit** : le run rejoué
  en casse 24. Le déséquilibre corrigés / cassés du run rejoué vient de ce
  qu'`explore_skills` est le meilleur des runs mesurés : un nouveau tirage le rattrape
  rarement.
- **Le gain dans les domaines visés (12 / 4, puis 9 / 4) reste dans la marge** : une
  quinzaine de verdicts, contre 5 / 3 pour le bruit.
- Signaler les skills ne change pas l'exactitude ; il fait gagner environ 1 s par ligne
  par rapport à v2.

**Conclusion.** Sur ces jeux (environ 1 100 lignes), la composition du jeu de skills ne
se mesure pas : la différence entre deux jeux raisonnables est sous le bruit. Le gain
vient du mode `explore` avec des skills, pas de leur nombre. On garde les 8 skills.
- L'effort utile porte maintenant sur la validation par un expert du contenu des skills
  (une règle fausse se propage à tous les libellés qu'elle couvre).
- Ensuite, l'intégration de `cascade_rejet` en production.
- Comparer deux jeux de skills demanderait un échantillon ciblé plusieurs fois plus
  grand, ou plusieurs runs rejoués de chaque variante.

### Recommandation

1. **`explore_skills` est le meilleur vérificateur mesuré**, sur la vérité terrain la plus
   solide. Il coûte environ 2 fois le temps de `json`.
   - En production, il peut tourner seul.
   - Il peut aussi ne reprendre que les cas où `json` hésite ou rejette : c'est là que le
     gain se concentre (rejets à tort, alternative proposée).
2. **Avant la production : faire valider les skills.** Chaque skill liste ses contradictions
   entre fiches et notices. Le skill `sante-bien-etre` est celui qui casse le plus ;
   c'est celui à relire en premier.
3. **À mesurer ensuite :**
   - le mode cascade ;
   - un skill après relecture, contre sa version brouillon ;
   - pour le flocage du bâtiment, sur lequel aucune fiche ne dit rien, l'effet d'une règle
     ajoutée par un expert.

## 00. Confirmation, diagnostic des erreurs, règle de décision (4 décembre, soir)

Tout est sur `qwen4-35b-moe`. Le second tirage est fait de 300 paires disjointes du premier
(`--exclude-sample`), avec les mêmes strates et les mêmes poids.

### Le gain des fiches ne se confirme pas

| Tirage | Variante | Rappel des erreurs | Rejets à tort | Corrigés | Cassés |
|---|---|---|---|---|---|
| 1 | json | 40,3 % | 8,3 % | — | — |
| 1 | passage_full | 46,1 % | 6,0 % | 18 | 9 |
| 2 | json | 36,5 % | 4,0 % | — | — |
| 2 | json_rep (bruit) | 42,6 % | 6,2 % | 11 | 6 |
| 2 | placebo_neutral | 37,4 % | 4,8 % | 6 | 6 |
| 2 | passage_full | 38,3 % | 5,0 % | 11 | 11 |
| 2 | passage_full, seuil 0,65 | 37,2 % | 5,0 % | 9 | 10 |

Sur les 600 paires des deux tirages, `passage_full` fait 29 corrigés pour 20 cassés. Le
simple rejeu du même prompt (`json_rep`) fait 20 contre 12. **L'effet des fiches, telles
qu'elles sont présentées, ne se distingue pas du bruit.** Le seuil de 0,65, qui nettoyait
les cassés sur le premier tirage, ne le fait plus sur le second. Il ne faut pas mettre les
fiches en production sous cette forme.

### Ce que le modèle laisse passer (71 erreurs acceptées par `json`, tirage 1)

**Famille A (39 cas) : le modèle doute mais accepte.**
- Ses propres scores désavouent le code : score médian du code jugé 55, alternative en
  avance de 7 points en médiane.
- Il accepte quand même, parce que la règle lui accorde le bénéfice du doute : il ne rejette
  que si l'alternative l'emporte de 20 points ou si le code tombe sous 40.
- Dans 6 cas, l'explication dit « je vérifie les notices » alors qu'aucun outil n'est
  disponible en mode `json`. Cette consigne périmée est à retirer.

**Famille B (32 cas) : le modèle est sûr de lui** (score médian 88). Relecture une à une :

| Qui a raison ? | Cas |
|---|---|
| Le modèle (l'étiquette humaine contredit une fiche ou la nomenclature) | 11 |
| L'humain, par convention de codage | 4 |
| Discutable | 17 |

Exemples du premier groupe : un psychologue à visée thérapeutique (8690F selon la fiche),
de la vente en ligne d'un produit précisé (4791B), du flocage d'isolation, une artiste
plasticienne.

**Les fiches sont là mais ne sont pas suivies.**
- Une fiche est montrée pour 59 des 71 erreurs, et elle cite le code humain dans 31 cas.
- `passage_full` n'en corrige pourtant que 14 : 12 en famille A, 2 en famille B.
- En famille B, la fiche cite le code humain 14 fois, pour 1 seule correction.

**Le score continu trie mieux que le verdict.**
- Sur la grille, ordonner les paires par le risque tiré des scores (score du code,
  avance de l'alternative) donne une AUC d'environ 0,80.
- Le verdict binaire ne donne que 0,66 à 0,70.
- Sur la triple annotation, l'écart est faible : 0,56 à 0,61.

### Règle de décision plus stricte : un compromis, pas un gain

- `strict10` : le code est rejeté dès que l'alternative l'emporte de 10 points.
- `strict0` : il est rejeté dès qu'elle fait au moins aussi bien.
- Dans les deux variantes, la consigne retire le bénéfice du doute ; le schéma de sortie
  change avec elle. Avec la règle par défaut, le prompt est identique octet pour octet
  (commit 908ef7e).

| Tirage | Variante | Rappel des erreurs | Rejets à tort | Corrigés | Cassés |
|---|---|---|---|---|---|
| 1 | json | 40,3 % | 8,3 % | — | — |
| 1 | strict10 | 57,9 % | 13,9 % | 21 | 12 |
| 1 | strict0 | 64,4 % | 15,3 % | 30 | 14 |
| 1 | passage_full_strict10 | 56,3 % | 9,3 % | 29 | 15 |
| 2 | json | 36,5 % | 4,0 % | — | — |
| 2 | strict10 | 51,0 % | 14,6 % | 20 | 24 |
| 2 | strict0 | 56,9 % | 16,3 % | 24 | 23 |
| 2 | passage_full_strict10 | 49,5 % | 11,3 % | 22 | 21 |

**Effet sur la grille**
- Ce qui est corrigé, ce sont des erreurs de famille A : `strict10` en reprend 19 sur 39,
  contre 2 sur 32 en famille B.
- Ce qui est cassé, ce sont des codes justes sur des libellés à plusieurs activités
  (SCI immobilières, conseil et informatique), c'est-à-dire des cas tranchés par convention.
- Le rappel gagne 15 points et les rejets à tort augmentent d'environ 10 points.
- C'est le point de fonctionnement de qwen3-6 en `json`, pour un appel 10 fois plus rapide.

**Triple annotation (600 tâches)**

| Variante | Accord majorité | Accord modèle-annotateur | Codes FASTTEXT : accord majorité | Corrigés | Cassés |
|---|---|---|---|---|---|
| json | 85,5 % | 81,5 % | 73,2 % | — | — |
| json_rep (bruit) | 85,1 % | 81,4 % | 72,2 % | 8 | 10 |
| passage_full | 86,0 % | 81,9 % | 70,6 % | 21 | 18 |
| strict10 | 79,3 % | 76,2 % | 60,3 % | 3 | 39 |
| strict0 | 76,8 % | 74,1 % | 53,1 % | 3 | 53 |
| passage_full_strict10 | 82,4 % | 78,9 % | 64,4 % | 19 | 38 |

Sur un flux proche de la production, où 78 % des codes sont validés par tous les
annotateurs, la règle stricte coûte cher :
- les codes validés à l'unanimité ne sont plus acceptés qu'à 83,5 % (90,4 % avec `json`) ;
- elle rattrape 1 seul des 12 codes rejetés par tous les annotateurs ;
- ses pertes portent surtout sur les codes FASTTEXT.

Ce qu'elle gagne sur la grille vient de ce que la grille surreprésente les erreurs.

### Recommandation mise à jour

1. **Garder `qwen4-35b-moe` en `json` avec la règle par défaut** comme vérificateur
   d'acceptation. Retirer de ses consignes la mention des notices, puisque le mode `json`
   n'a pas d'outil.
2. **Pas de fiches en production telles qu'elles sont.** Le modèle les lit (il les cite)
   mais ne les suit pas quand elles contredisent son intuition. Une piste serait de les
   présenter comme une règle qui s'impose, et non comme un contexte. Une autre serait de ne
   les injecter que si elles citent le code jugé ou l'alternative. Toute nouvelle version
   doit passer sur les deux tirages et contre le placebo.
3. **La règle stricte est un choix d'usage, pas un réglage à adopter.** Elle n'a de sens que
   pour signaler des codes à relire, quand on accepte environ 15 % de relectures inutiles.
   Pour ce tri, mieux vaut utiliser le score continu (AUC d'environ 0,80 sur la grille) avec
   un seuil choisi selon la capacité de relecture.
4. **Famille B : travailler la vérité terrain plutôt que le modèle.** Environ un tiers des
   erreurs que le modèle accepte avec assurance sont des étiquettes discutables ou fausses
   au regard des fiches. Elles faussent le rappel mesuré. Il faut les faire arbitrer, et
   écrire les conventions de codage qui manquent : multi-activité, vente en ligne,
   professions de santé.

## 0. Résultats sur `qwen4-35b-moe` (4 décembre, runs complets)

### Grille sur les 300 paires mises de côté (mêmes paires que la veille)

Les métriques sont pondérées ; corrigés / cassés sont comptés par rapport à `json`, sur les
300 paires. Le seuil de similarité est de 0,60 ; une fiche est montrée pour 85 à 88 % des
paires.

| Variante | Rappel des erreurs | Rejets à tort | Durée | Changés | Corrigés | Cassés |
|---|---|---|---|---|---|---|
| json | 40,3 % | 8,3 % | 4,3 s | — | — | — |
| json_rep (bruit) | 41,0 % | 6,6 % | 4,4 s | 15 | 9 | 6 |
| tool_verdict | 40,1 % | 8,7 % | 7,6 s | 30 | 14 | 16 |
| second_pass | 42,1 % | 7,9 % | 6,8 s | 15 | 8 | 7 |
| placebo_neutral | 41,2 % | 6,6 % | 4,6 s | 15 | 9 | 6 |
| **passage_full** | **46,1 %** | **6,0 %** | 4,6 s | 27 | **18** | **9** |
| passage_full_rerank | 45,2 % | 5,8 % | 4,6 s | 27 | 18 | 9 |
| passage_full_k2 | 45,4 % | 6,0 % | 4,5 s | 30 | 19 | 11 |
| passage_ctx | 42,9 % | 5,8 % | 4,6 s | 26 | 16 | 10 |
| fiche_full | 41,7 % | 7,2 % | 4,6 s | 22 | 13 | 9 |
| passage_full_neutral | 41,9 % | 5,2 % | 4,7 s | 27 | 16 | 11 |
| fiche_full_neutral | 39,3 % | 5,2 % | 4,7 s | 18 | 10 | 8 |
| second_pass + passage_full | 43,5 % | 5,8 % | 6,5 s | 33 | 20 | 13 |
| tool_verdict + passage_full | 42,8 % | 6,8 % | 7,6 s | 34 | 19 | 15 |

**Seuil (`passage_full`, rejoué sans appel) :**

| Seuil | Fiche montrée | Corrigés | Cassés |
|---|---|---|---|
| 0,60 | 88 % | 18 | 9 |
| 0,65 | 70 % | 14 | 5 |
| 0,70 | 45 % | 9 | 4 |
| 0,75 | 18 % | 7 | 2 |

Le seuil de 0,65 garde l'essentiel du gain en divisant presque les cassés par deux.

**Ce que cite la fiche (`passage_full`) :** les corrections viennent de fiches qui citent
le code humain, le code jugé ou les deux (9 corrigés, 5 cassés), mais aussi de fiches qui
n'en citent aucun (5 corrigés, 2 cassés), et de fiches qui citent un code jugé juste
(4 corrigés, 1 cassé). Le placebo ne corrige que 9 verdicts, pour 6
cassés.

### Triple annotation (600 tâches, toutes annotées 2 ou 3 fois)

| Variante | Accord majorité | Accord modèle-annotateur | Corrigés | Cassés |
|---|---|---|---|---|
| json | 85,5 % | 81,5 % | — | — |
| json_rep (bruit) | 85,1 % | 81,4 % | 8 | 10 |
| tool_verdict | 84,9 % | 81,1 % | 13 | 16 |
| second_pass | 83,7 % | 80,0 % | 9 | 19 |
| placebo_neutral | 84,6 % | 81,0 % | 8 | 13 |
| passage_full | 86,0 % | 81,9 % | 21 | 18 |
| passage_full_neutral | 86,4 % | 82,2 % | 20 | 15 |
| fiche_full_neutral | 86,4 % | 82,1 % | 20 | 15 |

L'accord moyen entre deux annotateurs est de 83,9 %.

| Code jugé (json) | Strate | Tâches | Accepté par le modèle |
|---|---|---|---|
| AUTO | unanime_ok | 317 | 96 % |
| AUTO | litigieux | 58 | 97 % |
| AUTO | unanime_faux | 11 | 73 % |
| FASTTEXT | unanime_ok | 151 | 78 % |
| FASTTEXT | litigieux | 62 | 66 % |

Cas litigieux (json) : 67 % des codes validés par 1 annotateur sur 3 sont acceptés, 90 % à
1 sur 2, 79 % à 2 sur 3. Le modèle accepte presque tous les codes AUTO, même ceux que les
humains discutent. `p_match` reste binaire.

### Recommandation

1. **Passer à `qwen4-35b-moe`**, avec le correctif `tool_choice="none"`. C'est la décision
   qui pèse le plus : 10 fois moins cher, proche du plafond humain sur la triple annotation.
   Le prix est un rappel des erreurs plus faible : un code faux sur deux passe encore.
2. **Fiches :** `passage_full` au seuil de 0,65, en mode `json`. Le gain est modeste
   (environ +4 points de rappel, −2 points de rejets à tort) et ne coûte pas de temps.
   Il est à confirmer par une seconde graine ou un second tirage de paires avant la mise en
   production.
3. **Abandonner `tool_verdict` et `second_pass`** sur ce modèle.
4. **Prochain chantier : les erreurs que le modèle laisse passer.** Il accepte 73 % des codes
   AUTO que tous les annotateurs rejettent. Les fiches ne suffisent pas ; il faut regarder du
   côté des instructions, par exemple exiger de nommer un concurrent sérieux avant
   d'accepter.

## 1. Ce qui a été construit

| Élément | Rôle |
|---|---|
| `src/guidelines/fiches.py` | Extraction des fiches anonymisées (S3 `guidelines/anonymized/naf2008/`). Le texte est nettoyé : sans commentaires, modifications suivies, en-têtes du wiki, sommaires ni modèles de courrier. Les codes cités sont validés contre la nomenclature, et les doublons et fiches supprimées sont marqués. Résultat : 306 fiches (299 actives) et 742 passages d'environ 150 mots. |
| `src/guidelines/index.py` | Recherche par embeddings (fiche entière ou passage), seuil de similarité, bonus optionnel aux passages qui citent le code jugé. Rendu de la fiche entière, ou du passage avec son contexte pour les fiches longues. |
| `MatchVerifier(guidelines=…)` | Bloc de consignes après la notice, présenté comme faisant foi ou comme simple information. En second passage, il ajoute la fiche de l'alternative. Sans fiche, le prompt est identique à l'octet près dans les trois modes (vérifié). |
| `src/evaluation/compare_verifier_variants.py` | Grille de variantes sur 300 paires de la partie mise de côté par les conventions. Chaque variante change un seul réglage. Les appels à prompt identique sont partagés, et `--import-run` reprend un run précédent. Les seuils plus hauts sont rejoués sans nouvel appel. L'effet est ventilé selon ce que cite la fiche montrée, et `review.parquet` sert à la relecture. |
| `src/evaluation/verifier_triple_annotation.py` | Évaluation contre la campagne de triple annotation (voir section 4). |

Couverture des fiches (rappel, partie mise de côté, 1 970 paires) :
- au seuil de 0,70, 42 % des paires reçoivent une fiche ;
- sur les erreurs, la première fiche cite le code humain dans 50 % des cas (74 % parmi les
  trois premières), contre 2 % pour une fiche tirée au hasard.

## 2. Modes de rendu des notices — `qwen3-6-35b-moe` (run complet, 300 paires)

Échantillon : 100 paires par strate.
- `serre` : écart entre les deux scores inférieur à 20 points dans le run de référence ;
- `erreur` : le code de production est faux ;
- `juste` : le code de production est juste.

Chaque paire est pondérée pour ramener les résultats à la partie mise de côté.

| Variante | Rappel des erreurs | Rejets à tort | Alternative = humain | Durée moyenne |
|---|---|---|---|---|
| json (réglage actuel) | 56,2 % | 17,6 % | 35,4 % | 42,7 s |
| tool_verdict | 55,8 % | **14,7 %** | 34,7 % | **30,0 s** |
| second_pass | **63,6 %** | 19,0 % | 29,2 % | 47,4 s |

Verdicts qui changent par rapport à `json` :

| Comparaison | Changés | Corrigés | Cassés | Lecture |
|---|---|---|---|---|
| json, rejoué contre le run de référence | 30 | 10 | 20 | bruit d'un run à l'autre (strates définies sur la référence, d'où un retour vers la moyenne) |
| tool_verdict | 32 | 18 | 14 | indiscernable du bruit (p ≈ 0,6) |
| second_pass | 37 | 21 | 16 | strate `erreur` : 9 / 1 (p ≈ 0,02) |

Deux mesures internes :
- **témoin de bruit.** Sur les 246 paires où `second_pass` ne se déclenche pas (prompt identique
  à `json`), 23 verdicts changent quand même (12 corrigés, 11 cassés), soit 9 %. Sur les
  53 paires où il se déclenche : 14 changent (9 corrigés, 5 cassés) ;
- **appels de `get_notices` en `tool_verdict`.** Le taux d'appel suit la difficulté : 27 %
  des paires sur la strate `erreur`, 18 % sur `serre`, 12 % sur `juste`.

**Recommandation.** `tool_verdict` est un gain net de coût (−30 % de durée) à qualité égale,
avec un peu moins de rejets à tort. `second_pass` aide à détecter les erreurs franches,
mais ne fait pas mieux sur les cas serrés. Les deux ne s'excluent pas.

## 3. Fiches de consignes — `qwen3-6-35b-moe` (grille partielle)

Le run a été interrompu par une dégradation de l'endpoint LLM partagé : les timeouts
et abandons se multipliaient. Chaque variante à fiches a jugé environ 90 des 300 paires,
et `json` les 300 (repris du run des modes). Seules les **comparaisons appariées** avec
`json` sont fiables : les métriques pondérées par variante portent sur des sous-ensembles
différents.

Toutes les variantes sont lancées au seuil de similarité de 0,60 : une fiche est alors
montrée pour environ 60 % des paires.

| Variante (un réglage changé par rapport à `passage_full`) | Paires | Changés | Corrigés | Cassés |
|---|---|---|---|---|
| passage_full (index par passage, fiche entière, « fait foi ») | 94 | 8 | 3 | 5 |
| passage_ctx (passage et contexte au lieu de la fiche entière) | 96 | 9 | 3 | 6 |
| fiche_full (index par fiche) | 103 | 9 | 6 | 3 |
| **passage_full_neutral (« pour information »)** | 88 | 7 | **7** | **0** |
| second_pass + passage_full | 69 | 9 | 4 | 5 |

Lecture :
- **La présentation compte plus que le découpage.** Une fiche « qui fait foi » pousse le
  modèle à rejeter des codes justes quand la fiche cite d'autres codes voisins : les rejets à
  tort montent à 21–24 % contre 17,6 %. Présentée comme simple information, elle ne casse rien
  sur cet échantillon, et ses 7 corrections se répartissent en 4 cas serrés, 1 erreur détectée et 2 codes
  justes que `json` rejetait à tort.
- **Seuil.** En rejouant 0,65 puis 0,70, on retire surtout des cassés pour la version
  « fait foi » (5 → 4 → 2). La version neutre garde l'essentiel de ses corrections jusqu'à 0,70
  (7 → 6 → 4).
- **Ce que cite la fiche.** Pour la version neutre, 5 des 7 corrections viennent de fiches
  qui citent le code jugé, alors juste : la fiche rassure le modèle sur un code qu'il rejetait.
  Les cas « la fiche cite le code humain seul » sont trop rares pour conclure.

**Prudence.** 7 contre 0 sur 88 paires est significatif au seuil de 5 %, mais sur un run
partiel et avec 4 variantes « fait foi » à côté. À confirmer sur le run complet avant toute
adoption.

## 4. Triple annotation — `qwen3-6-35b-moe` (partiel) : vérité terrain multiple et cas litigieux

**Source.** Lors de la campagne de triple annotation NAF 2025 (décembre 2024 – janvier 2025,
600 tâches, 3 annotateurs), chaque annotateur a aussi répondu à « le code NAF 2008 de
production est-il bon ? » (`NAF2008_OK`). C'est exactement la question du MatchVerifier,
posée 2 ou 3 fois de façon indépendante. Le golden set NAF 2025 publié sur S3 ne garde que les
codes 2025 : ces réponses n'étaient pas exploitées. Elles sont lues directement dans les
exports Label Studio, et les noms des annotateurs sont remplacés par A, B, C.

| Strate | Tâches | Lecture |
|---|---|---|
| unanime_ok | 468 | code validé par tous |
| unanime_faux | 12 | code rejeté par tous |
| litigieux | 120 | désaccord : 24 à 1/3 de « Oui », 49 à 1/2, 47 à 2/3 |

Échantillon : toutes les tâches litigieuses et unanimement fausses, plus 180 unanimement
bonnes tirées au hasard (pondérées). Mode de calcul du code jugé : AUTO (règles) 190,
FASTTEXT (modèle) 122.

Run partiel : l'endpoint s'est dégradé, et la reprise n'a plus obtenu aucune réponse.
`json` a jugé 197 des 312 tâches, chaque variante à fiches environ 190. Les chiffres
ci-dessous portent sur `json` ; les variantes sont comparées à `json` paire à paire.

**Le modèle face aux annotateurs** (`json`, pondéré) :

| | Valeur |
|---|---|
| Accord avec la majorité (hors égalités 1-1) | 77,2 % |
| Accord moyen modèle-annotateur | 74,8 % |
| Accord moyen entre deux annotateurs, sur les mêmes tâches | 83,9 % |

Le modèle, vu comme un annotateur de plus, reste 9 points sous l'accord entre humains.

| Strate | Tâches | Code accepté par le modèle | Verdict serré (écart < 20 points) |
|---|---|---|---|
| unanime_ok | 113 | 82,3 % | 9,7 % |
| litigieux | 75 | 66,7 % | 18,7 % |
| unanime_faux | 9 | 66,7 % | 55,6 % |

**Le biais principal vient de la source du code**, que le modèle ne voit pas :

| Code jugé | Strate | Tâches | Accepté par le modèle | Validé par les annotateurs |
|---|---|---|---|---|
| AUTO (règles) | unanime_ok | 74 | 99 % | 100 % |
| AUTO | litigieux | 36 | 92 % | 53 % |
| AUTO | unanime_faux | 8 | 75 % | 0 % |
| FASTTEXT (modèle) | unanime_ok | 39 | **51 %** | 100 % |
| FASTTEXT | litigieux | 39 | 44 % | 52 % |

Les codes AUTO viennent de libellés standards, que le modèle valide presque toujours,
même quand les humains hésitent ou rejettent. Les codes FASTTEXT viennent de libellés libres
et plus difficiles : le modèle y rejette la moitié des codes que tous les annotateurs
acceptent. C'est là que se concentrent ses rejets à tort, déjà visibles sur la partie mise
de côté (17,6 %).

**Cas litigieux.** Le modèle tranche autant qu'ailleurs :
- `p_match` est binaire ;
- le seul signal d'hésitation est l'écart entre les deux scores. Il est deux fois plus
  souvent serré sur les cas litigieux (18,7 %) que sur les cas unanimes bons (9,7 %) : c'est
  un indice utile pour repérer un cas discutable, mais faible ;
- le modèle ne suit pas la part d'annotateurs qui valident le code. `json` accepte 63 % des
  codes validés par 1 annotateur sur 3, 75 % à 1 sur 2, 59 % à 2 sur 3. Toutes variantes
  confondues, la tendance existe mais reste faible : 58 % d'acceptation à 0 sur 3, 54 % à 1
  sur 3, 74 % à 1 sur 2, 71 % à 2 sur 3, 81 % à 3 sur 3.

**Fiches et second passage sur cette vérité terrain** (corrigés / cassés par rapport à
`json`, contre la majorité) :

| Variante | Changés | Corrigés | Cassés |
|---|---|---|---|
| second_pass | 7 | 3 | 2 |
| passage_full (« fait foi ») | 13 | 6 | 4 |
| passage_ctx (« fait foi ») | 10 | 4 | 3 |

Rien de distinguable du bruit. Surtout, les fiches **ne changent pas le taux d'acceptation
des codes FASTTEXT** (47 % → 50 % avec `passage_full`, 52 % → 50 % avec `passage_ctx`, en
apparié). La sévérité du modèle sur les libellés difficiles ne vient pas d'un manque de
consignes. La variante neutre, la plus prometteuse sur la grille, n'a pas été passée sur
cette vérité terrain : c'est la prochaine à lancer.

## 5. Relancer

Les sorties sont dans `data/eval/verifier_variants_naf2008/<commit>/<modèle>/` et
`data/eval/verifier_triple_annotation_naf2008/<commit>/<modèle>/` (local, ignoré par git).
Elles comprennent `review.parquet`, avec les paires dont une fiche change le verdict, pour
relecture.

```bash
# Grille complète sur les 300 paires (copier d'abord sample.parquet d'un run précédent
# dans le nouveau dossier pour garder les mêmes paires, puis --resume)
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
  --variants modes,fiches --resume --concurrency 8
# Triple annotation, 600 tâches
NOMENCLATURE=naf2008 uv run -m src.evaluation.verifier_triple_annotation run \
  --variants json,json_rep,tool_verdict,second_pass,passage_full,passage_full_neutral,fiche_full_neutral,placebo_neutral \
  --concurrency 5
```

Second tirage disjoint et règle de décision :

```bash
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
  --variants regle --exclude-sample <dossier du tirage 1>/sample.parquet \
  --output data/eval/verifier_variants_naf2008/tirage2 --concurrency 8
```

Avec `qwen4-35b-moe`, les deux runs complets ont pris environ 1 h en parallèle
(environ 7 200 appels, concurrence totale de 13, aucun abandon).

Toute la population (section 0000), puis les cascades rejouées sans appel et le rapport
avec le bootstrap :

```bash
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
  --population all --n-samples 0 --variants json,explore_skills \
  --output data/eval/verifier_variants_naf2008/population --concurrency 8
D=data/eval/verifier_variants_naf2008/population/<commit>/qwen4-35b-moe
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants cascade --run-dir $D
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants report \
  --run-dir $D --variants complet
```

Environ 2 h 30 pour 13 381 appels à une concurrence de 8, aucun abandon. Le run se
reprend avec `--resume` s'il est interrompu.

Balayage du déclencheur de la cascade, sans appel (écrit `cascade_sweep.md`) :

```bash
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants cascade-sweep \
  --run-dir $D
```

Reste de la campagne 2024 (vérification hors échantillon), puis `cascade`, `report
--variants complet` et `cascade-sweep` comme ci-dessus :

```bash
uv run -m src.evaluation.prepare_naf2008_pairs --rest \
  --output data/eval/naf2008/pairs_rest_NAF2008.parquet
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
  --pairs data/eval/naf2008/pairs_rest_NAF2008.parquet --reference none \
  --population all --n-samples 0 --variants json,explore_skills \
  --output data/eval/verifier_variants_naf2008/reste_campagne --concurrency 8
```

Environ 1 h 40 pour 8 030 appels à une concurrence de 8, aucun abandon.
