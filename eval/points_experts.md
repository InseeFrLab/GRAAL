# Points à valider avec les experts NAF

Ce fichier liste les cas où le golden set NAF 2025 applique une règle qui n'est pas écrite dans les notices, ou qui les contredit. Chaque point se termine par la question à trancher.

Les chiffres viennent de l'évaluation de l'agent NAF (`SummaryAgenticClassifier`) sur les liasses triple-annotées (244) et double-annotées (1 074) du golden set. Les annotations sont notées `[annotateur 1, annotateur 2, (annotateur 3)]`. La « prod » est le modèle supervisé actuel.

Pourquoi ces points comptent : l'agent classe en lisant les notices. Quand les annotateurs suivent une convention que les notices n'écrivent pas, l'agent se trompe de façon systématique, alors que la prod l'a apprise de ses données d'entraînement. Une fois validées, ces conventions pourront être écrites dans les consignes de l'agent.

---

## 1. Services à la personne non cités : 96.99H par défaut ?

**Constat.** Les annotateurs mettent en 96.99H (« Toutes les autres activités de service aux personnes n.c.a. ») des activités que la notice ne cite pas : coaching, conciergerie, hôtessariat, graphologie, accompagnement parental. L'agent cherche un code plus précis et ne trouve 96.99H que 2 fois sur 17. La prod le trouve 7 fois.

| Libellé | Annotations | Agent |
|---|---|---|
| Concierge | 96.99H ×3 | 81.10Y |
| Conciergerie | 96.99H ×2 | 68.32H |
| Hôtessariat | 96.99H ×3 | 82.30Y |
| GRAPHOLOGUE | 96.99H ×3 | 74.99Y |
| Accompagnement périnatal et parental | 96.99H ×3 | 85.59H |
| Coaching personnel | 96.99H ×3 | 96.99H |
| Coach de sport | 85.51Y, 96.99H, 96.99H | 85.51Y |
| Coach professionnel / formateur (entreprises) | 96.99H, 85.59G | 85.59G |
| Coaching équestre, enseignement en face à face ou en ligne | 96.99H, 93.19Y | 85.51Y |

**Ce que disent les notices.**
- La notice de 96.99H ne cite aucune de ces activités.
- La notice de 80.01Y exclut « les services de conciergerie, réception et portiers » et les renvoie vers 81.10Y. C'est ce renvoi que l'agent a suivi pour « Concierge ».
- La notice de 85.51Y comprend « les activités des instructeurs, professeurs et coaches professionnels » sportifs.
- À l'inverse, « HEURE DE MENAGE ET CONCIERGERIE » est codé 81.21Y par les deux annotateurs.

**Questions.**
- Un service à la personne qu'aucune notice ne cite va-t-il toujours en 96.99H ?
- Conciergerie : 96.99H pour une conciergerie de services aux particuliers et 81.10Y pour une conciergerie d'immeuble, comme l'indique le renvoi de 80.01Y ? Et que faire de « Concierge » seul ?
- Coaching : où passe la frontière entre 96.99H (coaching personnel), 85.51Y (coach sportif), 85.59G ou 70.20Y (coaching professionnel) ? « Coach de sport » en 96.99H est-il voulu ?

## 2. Petit bricolage chez les particuliers : 81.21Y ?

**Constat.** Le petit bricolage à domicile est codé 81.21Y (« Nettoyage courant des bâtiments »), avec souvent un troisième annotateur en 96.91Y. L'agent répond 43.39Y, 43.99H ou 96.99H.

| Libellé | Annotations | Agent |
|---|---|---|
| Prestations de petit bricolage avec travaux n'excédant pas 2.00 heures | 81.21Y, 81.21Y, 96.91Y | 96.99H |
| Services bricolage chez des particuliers | 81.21Y, 81.21Y, 96.91Y | 43.99H |
| Travaux de petits bricolages hors activités réglementées du bâtiment | 81.21Y, 81.21Y, 96.91Y | 43.39Y |
| Travaux de bricolage et entretien des lieux de vie (pose meuble, peinture…) | 81.21Y ×3 | 43.39Y |

**Ce que disent les notices.**
- La notice de 81.21Y ne parle que de nettoyage général.
- Celle de 96.91Y couvre « une série de services domestiques » et précise : « Lorsqu'une seule activité est exercée, elle est classée en fonction de cette activité ».
- Aucune notice ne cite le bricolage, en dehors du commerce de matériel de bricolage.

**Questions.**
- Le petit bricolage, plafonné à 2 h dans le cadre des services à la personne, va-t-il en 81.21Y ? Est-ce que 96.91Y peut convenir quand il est combiné à d'autres services domestiques ?
- À partir de quand faut-il basculer vers les travaux de construction (43.xx) : pose de meubles, peinture ?

## 3. « Livraison à domicile » sans précision : 53.20G ou 53.20H ?

**Constat.** Les annotateurs codent la livraison à domicile sans autre précision en 53.20G (« Livraison de colis »). L'agent et la prod répondent 53.20H. Avec l'outil de recherche, l'agent bascule plus souvent vers 53.20H : 3 erreurs de ce type sur le dernier run.

| Libellé | Annotations | Agent | Prod |
|---|---|---|---|
| LIVRAISON A DOMICILE | 53.20G ×3 | 53.20G | 53.20H |
| Livraison à domicile à vélo | 53.20G, 53.20G, 53.20H | 53.20H | 53.20H |
| Livraison | 53.20G ×2 | 53.20G | 53.20H |

**Ce que disent les notices.** La notice semble aller contre le golden set :
- 53.20H comprend également « les services de livraison à domicile, hors livraison de colis et paquets de type postal » ;
- 53.20G ne parle que de « lettres et de colis et paquets (de type postal) ».

**Question.** Sans mention de colis ni de repas, faut-il coder 53.20G (convention des annotateurs) ou 53.20H (lecture littérale de la notice) ? Si c'est 53.20G, sur quel critère ?

## 4. Chevaux : pension, valorisation, palefrenier, maréchal-ferrant en 01.62Y

**Constat.** C'est la plus grosse série d'erreurs. 01.62Y (« Activités de soutien à la production animale ») est le label de 217 liasses doubles, dont 158 concernent les chevaux : pension, valorisation, palefrenier, maréchal-ferrant. Sur ces 158 liasses, l'agent ne trouve 01.62Y que 21 fois et la prod 95 fois. L'agent répond 01.43Y (élevage d'équidés, 53 fois), 93.19Y (29 fois) ou 96.99G (20 fois).

| Libellé | Annotations | Agent |
|---|---|---|
| pension pour chevaux, travail et valorisation du cheval, élevage équin | 01.62Y ×2 | 01.43Y |
| Pension pour chevaux, comportementaliste équin (dresseur) | 01.62Y ×2 | 96.99G |
| Pension Valorisation / Travail du cheval | 01.62Y, 93.19Y | 93.19Y |
| palefrenière soigneuse | 01.62Y ×2 | 96.99G |
| Prise en pension, gardiennage et valorisation d'équidés | 01.62Y, 93.19Y | 01.43Y |

**Ce que disent les notices.**
- 01.62Y comprend « pension et entretien d'animaux de ferme », « services de haras » et « les activités des maréchaux-ferrants ».
- Elle exclut « les activités de prise en pension d'animaux de compagnie », renvoyées vers 96.99G, et « la mise à disposition d'un espace pour les activités de prise en pension d'animaux uniquement », renvoyée vers 68.20H.
- 01.43Y exclut l'exploitation d'écuries et de centres d'équitation sans élevage, renvoyée vers 93.19Y.

**Questions.**
- Un cheval de loisir en pension est-il toujours un « animal de ferme », donc 01.62Y, et jamais un animal de compagnie, donc 96.99G ?
- « Pension + élevage » : 01.62Y ou 01.43Y ? Quelle activité l'emporte ?
- « Valorisation / travail du cheval » : 01.62Y ou 93.19Y ? Sur 6 de ces liasses, le second annotateur a mis 93.19Y.

## 5. Massages et techniques corporelles : 86.96Y ou 86.99Y ?

**Constat.** « Réflexologie plantaire Thaïe » est codé 86.96Y par les trois annotateurs. Or plusieurs notices renvoient le massage thaï vers 86.99Y :
- 86.96Y exclut « les techniques de traitement du corps (par exemple shiatsu, massage thaïlandais, watsu…) » ;
- 96.99H fait le même renvoi vers 86.99Y.

Dans une version de test, l'agent avait suivi ce renvoi et répondu 86.99Y.

**Question.** Quand un libellé combine une technique citée en 86.96Y (réflexologie) et une technique renvoyée vers 86.99Y (massage thaï), laquelle prime ?

## 6. Fiabilité du golden set : comment le label est-il tranché ?

**Constat.**
- Sur 403 erreurs de l'agent, 49 correspondent au code d'un autre annotateur que celui retenu (12 en triple, 37 en double).
- Sur les 115 liasses doubles discordantes, l'agent ne trouve le label retenu que 36 % du temps, mais il donne le code de l'un des deux annotateurs dans 68 % des cas. La prod fait à peu près pareil : 37 % et 62 %.
- Certains libellés sont trop courts pour être tranchés sans contexte, par exemple « Concierge », « Livraison » ou « hôtessariat ».

**Questions.**
- Pour une liasse double discordante, comment le label a-t-il été choisi : arbitrage par un expert, ou règle fixe ?
- Faut-il exclure de l'évaluation les libellés jugés inclassables sans contexte, ou les annoter à part ?

---

## Note de méthode

Si ces conventions sont ajoutées aux consignes de l'agent, son score sur ce même golden set va mécaniquement monter. Pour mesurer un vrai gain, il faudra les évaluer sur des liasses mises de côté, qui n'ont pas servi à les identifier.
