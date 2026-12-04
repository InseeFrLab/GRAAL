# Fiches de consignes SIRENE et MatchVerifier : évaluation (NAF 2008)

_Décembre 2026. Version agrégée, sans libellé ni nom d'annotateur : les libellés sont
soumis au secret statistique. Les sorties détaillées restent en local, sous `data/eval/`
(dossiers ignorés par git)._

## En bref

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

Avec `qwen4-35b-moe`, les deux runs complets ont pris environ 1 h en parallèle
(environ 7 200 appels, concurrence totale de 13, aucun abandon).
