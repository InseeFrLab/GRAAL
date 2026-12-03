# Fiches de consignes SIRENE et MatchVerifier : évaluation (NAF 2008)

_Décembre 2026. Version agrégée, sans libellé ni nom d'annotateur : les libellés sont
soumis au secret statistique. Les sorties détaillées restent en local, sous `data/eval/`
(dossiers ignorés par git)._

## En bref

1. **Le bruit domine.** À prompt identique, le MatchVerifier change environ **9 à 10 %** de
   ses verdicts d'un run à l'autre. `p_match` est en pratique binaire : aucune paire entre
   0,1 et 0,9, car le modèle tranche pendant son raisonnement. Tout écart entre variantes se lit
   donc en corrigés / cassés appariés, contre ce bruit.
2. **Modes de rendu des notices** (300 paires, run complet) :
   - `tool_verdict` (le verdict devient un outil, le modèle peut lire des notices) : même
     rappel, un peu moins de rejets à tort (14,7 % contre 17,6 %), **environ 30 % plus rapide**.
     Le modèle appelle `get_notices` dans 19 % des cas.
   - `second_pass` (relance avec la notice de l'alternative si le verdict est serré) :
     +7 points de rappel des erreurs. C'est le seul effet net, et il porte sur la strate
     `erreur` (9 corrigés, 1 cassé, test du signe p ≈ 0,02).
3. **Fiches de consignes** (grille partielle, environ 90 paires par variante) :
   - présentée **« pour information »** (`passage_full_neutral`), la fiche corrige
     **7 verdicts et n'en casse aucun** (p ≈ 0,02) ;
   - présentée comme **faisant foi** (`passage_full`, `passage_ctx`), elle casse autant ou
     plus qu'elle ne corrige, et fait monter les rejets à tort ;
   - à confirmer sur le run complet (reprenable).
4. **Triple annotation** (nouvelle vérité terrain, 2 ou 3 annotateurs par libellé) :
   - sur les codes **FASTTEXT que tous les annotateurs valident**, le modèle en **rejette
     près de la moitié** ;
   - sur les codes AUTO, il les accepte presque tous ;
   - les fiches ne changent rien à ce biais.

   Le premier gisement est donc la sévérité du vérificateur sur les libellés difficiles,
   plus que l'apport de consignes.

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

## 2. Modes de rendu des notices (run complet, 300 paires)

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

## 3. Fiches de consignes (grille partielle)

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

## 4. Triple annotation : vérité terrain multiple et cas litigieux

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

## 5. Suites proposées

1. **Terminer les deux runs** (reprenables, voir ci-dessous) avant de décider. Priorité à
   `passage_full_neutral` et `fiche_full`, les deux seules variantes à fiches positives.
2. **Variante à ajouter : `fiche_full_neutral`** (index par fiche, présentation neutre),
   qui combine les deux réglages favorables. Ajouter aussi un **placebo** : une fiche tirée
   au hasard, présentée pareil. Il dira si l'effet vient du contenu ou du simple ajout
   de texte.
3. **Sévérité sur les libellés FASTTEXT.** C'est le principal écart avec les annotateurs.
   Piste : relire les rejets de codes unanimement validés (`results.parquet` du run de triple
   annotation, local), pour voir s'il s'agit de libellés vagues où l'humain accepte un code
   plausible alors que le modèle exige une correspondance stricte. Les instructions du
   vérificateur pourraient alors dire ce qui suffit pour accepter un code.
4. **Adopter `tool_verdict`** : c'est un gain de coût qui ne dépend pas des fiches.
5. Le bruit d'environ 10 % limite ce que 300 paires permettent de voir. Pour départager deux
   variantes proches, mieux vaut **répéter les appels** (2 ou 3 tirages par paire, vote) que
   d'agrandir l'échantillon.

## Reprendre les runs

```bash
# Grille des fiches (le dossier du run est celui du commit de lancement)
NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
  --variants json,passage_full,passage_ctx,fiche_full,passage_full_neutral,second_pass+passage_full \
  --import-run data/eval/verifier_variants_naf2008/v0.0.1-81-gf54d06b/qwen3-6-35b-moe \
  --concurrency 6
# Triple annotation, dans le même dossier
NOMENCLATURE=naf2008 uv run -m src.evaluation.verifier_triple_annotation run \
  --variants json,second_pass,passage_full,passage_ctx,passage_full_neutral \
  --n-unanimous-ok 180 --resume \
  --run-dir data/eval/verifier_triple_annotation_naf2008/v0.0.1-81-gf54d06b/qwen3-6-35b-moe \
  --concurrency 6
```

L'endpoint partagé sature au-delà d'une concurrence totale d'environ 13 : au-delà, les
timeouts font abandonner des paires. Ces paires sont reprises par `--resume`.
