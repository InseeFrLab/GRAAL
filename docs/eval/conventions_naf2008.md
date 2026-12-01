# Conventions de codage APE candidates (NAF rév. 2)

Incohérences libellé / code / notice relevées par le MatchVerifier (`v0.0.1-46-gb753427/qwen3-6-35b-moe`), regroupées par couple (code humain → code lu dans la notice), puis diagnostiquées par LLM. Méthode : cf. `src.evaluation.conventions_naf2008`. **Aucune règle de ce rapport n'est validée** : ce sont des candidates à soumettre à RIAS.

## Population

- 6732 paires vérifiées ; 2157 incohérences (32.0%), c'est-à-dire des paires où le code lu dans la notice diffère du code humain.
- 1970 paires (29%) mises de côté avant analyse ; 1535 incohérences en découverte.

| Type d'incohérence | Découverte |
|---|---|
| faux_rejet | 616 |
| erreur_manquee | 558 |
| alternative_divergente | 361 |

## Couples récurrents

- 41 couples reviennent au moins 5 fois en découverte ; ils couvrent 498 incohérences (32%).
- **Généralisation** : 38 de ces couples (93%) réapparaissent dans la partie mise de côté, avec 86% du volume attendu si la fréquence se maintenait.

## Statut des couples

Le LLM a diagnostiqué 41 couples sur 41. Son diagnostic est corrigé par deux garde-fous tirés des données : un couple dont l'asymétrie est inférieure à 75% (sens inverse fréquent) est une frontière à trancher, et un code lu que les annotateurs remplacent par au moins 3 codes différents signale un désaccord entre annotateurs.

| Statut | Couples | Incohérences couvertes |
|---|---|---|
| Conventions candidates | 23 | 270 |
| Désaccords entre annotateurs | 9 | 163 |
| Frontières à trancher | 8 | 60 |
| Erreurs de lecture du vérificateur | 1 | 5 |

Colonnes des tableaux : *Part du code* = part des paires de ce code humain concernées ; *Asymétrie* = part des incohérences du couple dans ce sens plutôt qu'en sens inverse (100 % = jamais l'inverse) ; *Moteur* = faux rejets où le moteur de règles de production avait déjà codé le code humain ; *Mis de côté* = incohérences observées / attendues dans la partie mise de côté ; *Couverture* = part des libellés présentés que la règle couvre.

## Conventions candidates

Pratique constante, dans un seul sens, sur un critère du libellé. À faire valider : RIAS confirme la règle (elle entre dans la base) ou la rejette (c'est alors une erreur d'annotation récurrente, à corriger dans les consignes).

| # | Code humain | Code lu | Paires | Part du code | Asymétrie | Moteur | Mis de côté | Contredit la notice | Règle candidate | Couverture |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 9609Z Autres services personnels n.c.a. | 8690F Activités de santé humaine non classées ailleurs | 38 | 22% | 97% | 3 | 9 / 15.7 | oui | Un libellé qui mentionne un titre de praticien en bien-être ou thérapie non médicale (psychologue, sophrologue, naturopathe, hypnothérapeute, énergéticien, shiatsu) ou des termes comme « thérapie », « bien-être » ou « coaching », se code en 96.09Z, et non en 86.90F. | 100% |
| 4 | 6820B Location de terrains et d'autres biens immobiliers | 6832A Administration d'immeubles et autres biens immobiliers | 26 | 6% | 100% | 20 | 9 / 10.8 | non | Un libellé qui mentionne la propriété, l'acquisition ou la détention de biens immobiliers se code en 68.20B, et non en 68.32A, sauf si la gestion est explicitement précisée comme étant pour compte de tiers. | 100% |
| 6 | 6820B Location de terrains et d'autres biens immobiliers | 6810Z Activités des marchands de biens immobiliers | 25 | 6% | 93% | 18 | 9 / 10.3 | non | Un libellé qui associe l'acquisition de biens immobiliers à des activités de gestion, d'administration, d'exploitation ou de location se code en 68.20B, et non en 68.10Z, même si l'achat ou la vente est cité en premier. | 96% |
| 7 | 8559B Autres enseignements | 8559A Formation continue d'adultes | 23 | 43% | 100% | 1 | 8 / 9.5 | oui | Un libellé qui mentionne une activité de formation, de formateur ou d'organisme de formation se code en 85.59B, et non en 85.59A. | 100% |
| 8 | 6820B Location de terrains et d'autres biens immobiliers | 6820A Location de logements | 22 | 5% | 81% | 9 | 7 / 9.1 | oui | Un libellé qui mentionne l'acquisition, l'administration, la gestion par bail ou l'exploitation de « tous immeubles » ou de « biens immobiliers » se code en 68.20B, et non en 68.20A. | 55% |
| 11 | 8121Z Nettoyage courant des bâtiments | 4339Z Autres travaux de finition | 14 | 10% | 93% | 9 | 3 / 5.8 | oui | Un libellé qui décrit des interventions non qualifiées sur un bâtiment à l’aide de termes comme « homme toutes mains », « petit bricolage » ou « travaux » se code en 81.21Z, et non en 43.39Z, sauf si l’activité est explicitement un nettoyage spécialisé ou post-construction. | 100% |
| 12 | 9609Z Autres services personnels n.c.a. | 8551Z Enseignement de disciplines sportives et d'activités de loisirs | 14 | 8% | 100% | 1 | 4 / 5.8 | oui | Un libellé qui mentionne un « coach » ou un « coaching » se code en 96.09Z, et non en 85.51Z, sauf si l'activité relève explicitement d'une école ou d'un enseignement formel de discipline sportive. | 100% |
| 14 | 8121Z Nettoyage courant des bâtiments | 8110Z Activités combinées de soutien lié aux bâtiments | 12 | 9% | 100% | 7 | 5 / 5.0 | oui | Un libellé qui mentionne le nettoyage ou l'entretien courant, éventuellement assorti de termes de polyvalence (multi-services, bricolage, jardinage, conciergerie, maintenance, homme toutes mains), se code en 81.21Z, et non en 81.10Z, sauf si le libellé précise explicitement une gestion contractuelle de services combinés ou une prestation de facility management. | 100% |
| 15 | 6820A Location de logements | 5520Z Hébergement touristique et autre hébergement de courte durée | 11 | 6% | 79% | 5 | 10 / 4.6 | oui | Un libellé qui mentionne une location de logement meublé ou un statut de loueur (LMNP, BIC, Airbnb, courte durée, saisonnier, économie collaborative) se code en 68.20A, et non en 55.20Z, sauf si le libellé précise explicitement une vocation touristique pure ou des prestations para-hôtelières. | 100% |
| 19 | 9329Z Autres activités récréatives et de loisirs | 9001Z Arts du spectacle vivant | 9 | 17% | 100% | 8 | 2 / 3.7 | non | Un libellé qui mentionne un DJ, un animateur musical, un discomobile ou des animations musicales/ludiques en prestation événementielle se code en 93.29Z, et non en 90.01Z, sauf si l'activité est explicitement celle d'une troupe de spectacle, d'un orchestre ou d'un artiste indépendant vendant un spectacle vivant (concert, théâtre, danse). | 100% |
| 20 | 9003B Autre création artistique | 9003A Création artistique relevant des arts plastiques | 8 | 29% | 100% | 0 | 2 / 3.3 | oui | Un libellé qui contient les termes « artiste » ou « auteur » se code en 90.03B, et non en 90.03A. | 100% |
| 21 | 1085Z Fabrication de plats préparés | 5610C Restauration de type rapide | 7 | 78% | 100% | 0 | 1 / 2.9 | oui | Un libellé qui mentionne la fabrication ou la préparation de plats ou pizzas, même accompagné de termes indiquant la vente à emporter, la livraison ou le caractère ambulant, se code en 10.85Z, et non en 56.10C. | 100% |
| 24 | 8121Z Nettoyage courant des bâtiments | 9529Z Réparation d'autres biens personnels et domestiques | 7 | 5% | 100% | 1 | 1 / 2.9 | oui | Un libellé qui mentionne « homme toutes mains », « petit bricolage » ou « services à la personne » se code en 81.21Z, et non en 95.29Z. | 100% |
| 25 | 1399Z Fabrication d'autres textiles n.c.a. | 1392Z Fabrication d'articles textiles, sauf habillement | 6 | 46% | 100% | 0 | 2 / 2.5 | oui | Un libellé qui mentionne la fabrication d'articles ou objets textiles de manière générique, artisanale, sur mesure ou en petites séries se code en 13.99Z, et non en 13.92Z. | 100% |
| 26 | 6820B Location de terrains et d'autres biens immobiliers | 4110C Promotion immobilière d'autres bâtiments | 6 | 1% | 100% | 6 | 2 / 2.5 | non | Un libellé qui décrit l'acquisition, la construction et la gestion de biens immobiliers sans mention explicite de vente se code en 68.20B, et non en 41.10C. | 100% |
| 27 | 8121Z Nettoyage courant des bâtiments | 8810A Aide à domicile | 6 | 4% | 100% | 2 | 1 / 2.5 | oui | Un libellé qui mentionne « aide à la personne », « aide à domicile » ou « tâches ménagères / aide ménagère » se code en 81.21Z, et non en 88.10A. | 100% |
| 28 | 8121Z Nettoyage courant des bâtiments | 9609Z Autres services personnels n.c.a. | 6 | 4% | 100% | 3 | 1 / 2.5 | oui | Un libellé qui mentionne une activité de nettoyage, ménage ou entretien courant se code en 81.21Z, et non en 96.09Z, même si l'activité est exercée à domicile ou pour des particuliers. | 100% |
| 29 | 4520A Entretien et réparation de véhicules automobiles légers | 4511Z Commerce de voitures et de véhicules automobiles légers | 5 | 9% | 83% | 0 | 1 / 2.1 | oui | Un libellé qui mentionne l'achat, la vente ou le négoce de véhicules automobiles légers sans préciser « concession » ou « grossiste », se code en 45.20A, et non en 45.11Z. | 100% |
| 30 | 4789Z Autres commerces de détail sur éventaires et marchés | 4719B Autres commerces de détail en magasin non spécialisé | 5 | 12% | 100% | 3 | 1 / 2.1 | oui | Un libellé qui décrit une vente généraliste de produits variés (alimentaires et non alimentaires, « bazar », « tous produits ») sans préciser le lieu de vente se code en 47.89Z, et non en 47.19B. | 100% |
| 32 | 5610A Restauration traditionnelle | 5610C Restauration de type rapide | 5 | 11% | 83% | 1 | 2 / 2.1 | oui | Un libellé qui mentionne un établissement de type restaurant, crêperie, pizzeria, brasserie ou les termes « restauration traditionnelle » ou « petite restauration » se code en 56.10A, et non en 56.10C, même s'il évoque des ventes à emporter ou en livraison. | 100% |
| 34 | 5911B Production de films institutionnels et publicitaires | 5911A Production de films et de programmes pour la télévision | 5 | 19% | 100% | 0 | 0 / 2.1 | non | Un libellé qui mentionne une production audiovisuelle ou vidéo de manière générique, ou à destination d’entreprises, de réseaux sociaux ou de clients divers, sans cibler la télévision ou le cinéma, se code en 59.11B, et non en 59.11A. | 100% |
| 38 | 7490B Activités spécialisées, scientifiques et techniques diverses | 7112B Ingénierie, études techniques | 5 | 19% | 83% | 0 | 5 / 2.1 | non | Un libellé qui mentionne un conseil, un audit, un bilan ou une étude dans les domaines de l'environnement, de l'efficacité énergétique ou du diagnostic technique se code en 74.90B, et non en 71.12B. | 100% |
| 41 | 9609Z Autres services personnels n.c.a. | 9604Z Entretien corporel | 5 | 3% | 100% | 0 | 0 / 2.1 | non | Un libellé qui mentionne le « bien-être », la « relaxation », la « sophrologie » ou des « techniques manuelles » à visée non thérapeutique se code en 96.09Z, et non en 96.04Z, sauf si le libellé évoque explicitement un cadre structuré type « institut », « spa », « sauna », « bain » ou « centre de remise en forme ». | 100% |

## Désaccords entre annotateurs

La notice désigne un code ; les annotateurs en retiennent plusieurs autres selon les cas. Chaque couple pris seul ressemble à une convention, mais ensemble ils se contredisent : RIAS doit dire quel code retenir.

| Code lu | Paires | Codes retenus par les annotateurs |
|---|---|---|
| 6420Z Activités des sociétés holding | 135 | 6430Z, 6630Z, 6820B, 7010Z, 7022Z, 8211Z |
| 7311Z Activités des agences de publicité | 28 | 5814Z, 6201Z, 7021Z |

| # | Code humain | Code lu | Paires | Part du code | Asymétrie | Moteur | Mis de côté | Contredit la notice | Règle candidate | Couverture |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6630Z Gestion de fonds | 6420Z Activités des sociétés holding | 51 | 86% | 100% | 6 | 12 / 21.1 | oui | Un libellé qui mentionne l'acquisition, la détention ou la gestion de titres, valeurs mobilières ou participations se code en 66.30Z, et non en 64.20Z. | 100% |
| 3 | 7010Z Activités des sièges sociaux | 6420Z Activités des sociétés holding | 28 | 68% | 100% | 0 | 11 / 11.6 | oui | Un libellé qui mentionne une « holding », une « prise de participation », une « détention de parts/actions » ou une « gestion de portefeuille » se code en 70.10Z, et non en 64.20Z. | 40% |
| 5 | 6820B Location de terrains et d'autres biens immobiliers | 6420Z Activités des sociétés holding | 25 | 6% | 100% | 14 | 9 / 10.3 | oui | Un libellé qui mentionne l'acquisition, la gestion ou la location de biens immobiliers se code en 68.20B, et non en 64.20Z, même s'il inclut également des biens mobiliers ou des participations. | 100% |
| 9 | 7021Z Conseil en relations publiques et communication | 7311Z Activités des agences de publicité | 18 | 45% | 100% | 4 | 6 / 7.4 | oui | Un libellé qui mentionne « agence de communication », « community management », « création », « webmarketing » ou « communication » se code en 70.21Z, et non en 73.11Z. | 100% |
| 13 | 6430Z Fonds de placement et entités financières similaires | 6420Z Activités des sociétés holding | 12 | 100% | 100% | 0 | 9 / 5.0 | oui | Un libellé qui décrit la détention passive de parts, d'actions ou la prise de participations dans des sociétés exploitantes ou d'exercice libéral (SEL), sans mention de gestion active se code en 64.30Z, et non en 64.20Z. | 100% |
| 16 | 7022Z Conseil pour les affaires et autres conseils de gestion | 6420Z Activités des sociétés holding | 10 | 5% | 100% | 0 | 4 / 4.1 | oui | Un libellé qui mentionne la prise, la détention ou la gestion de participations ou de titres se code en 70.22Z, et non en 64.20Z. | 100% |
| 18 | 8211Z Services administratifs combinés de bureau | 6420Z Activités des sociétés holding | 9 | 23% | 100% | 0 | 4 / 3.7 | oui | Un libellé qui mentionne une activité de holding, la prise de participations ou la détention de titres se code en 82.11Z, et non en 64.20Z. | 100% |
| 33 | 5814Z Édition de revues et périodiques | 7311Z Activités des agences de publicité | 5 | 31% | 100% | 1 | 2 / 2.1 | oui | Un libellé qui mentionne la création de contenus numériques, les réseaux sociaux, l'influence ou la rédaction web se code en 58.14Z, et non en 73.11Z. | 100% |
| 35 | 6201Z Programmation informatique | 7311Z Activités des agences de publicité | 5 | 6% | 100% | 0 | 2 / 2.1 | oui | Un libellé qui mentionne la création de sites web, de logiciels, d'applications ou de contenus numériques (digital, community manager, chartes graphiques) se code en 62.01Z, et non en 73.11Z. | 100% |

## Frontières à trancher

Les annotateurs vont dans les deux sens : la frontière entre les deux codes n'est pas tranchée. C'est une ambiguïté à arbitrer, pas une convention.

| # | Code humain | Code lu | Paires | Part du code | Asymétrie | Moteur | Mis de côté | Contredit la notice | Règle candidate | Couverture |
|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 4791A Vente à distance sur catalogue général | 4791B Vente à distance sur catalogue spécialisé | 17 | 16% | 65% | 0 | 13 / 7.0 | oui | Un libellé qui mentionne explicitement la vente par internet, l'e-commerce ou la vente à distance se code en 47.91A, et non en 47.91B, sauf si l'activité relève d'une autre section. | 100% |
| 17 | 4791B Vente à distance sur catalogue spécialisé | 4791A Vente à distance sur catalogue général | 9 | 11% | 35% | 0 | 5 / 3.7 | non | — | 100% |
| 22 | 4941A Transports routiers de fret interurbains | 4941B Transports routiers de fret de proximité | 7 | 22% | 58% | 0 | 1 / 2.9 | oui | Un libellé qui mentionne un transport de marchandises, du convoyage ou du béton sans préciser la distance ou le caractère urbain/interurbain se code en 49.41A, et non en 49.41B. | 100% |
| 23 | 7022Z Conseil pour les affaires et autres conseils de gestion | 7490B Activités spécialisées, scientifiques et techniques diverses | 7 | 3% | 70% | 1 | 2 / 2.9 | oui | Un libellé qui mentionne explicitement un « conseil » ou un « accompagnement » lié à un secteur spécialisé ou une thématique technique se code en 70.22Z, et non en 74.90B. | 100% |
| 31 | 4941B Transports routiers de fret de proximité | 4941A Transports routiers de fret interurbains | 5 | 33% | 42% | 0 | 1 / 2.1 | non | Un libellé qui combine transport de marchandises et location de véhicules avec conducteur, sans préciser de distance ou de tonnage se code en 49.41B, et non en 49.41A sauf si le libellé précise explicitement une activité de déménagement (49.42Z) ou une distance interurbaine/longue course. | 100% |
| 36 | 6820A Location de logements | 6820B Location de terrains et d'autres biens immobiliers | 5 | 3% | 19% | 1 | 5 / 2.1 | oui | Un libellé qui mentionne la location ou la gestion d'immeubles bâtis ou de locaux sans préciser un usage commercial, industriel ou agricole, ou qui évoque le caractère « meublé », se code en 68.20A, et non en 68.20B. | 100% |
| 39 | 8211Z Services administratifs combinés de bureau | 8219Z Photocopie, préparation de documents et autres activités spécialisées de soutien de bureau | 5 | 13% | 56% | 0 | 2 / 2.1 | oui | Un libellé qui mentionne des tâches administratives, du secrétariat ou de l'assistance administrative pour le compte d'entreprises se code en 82.11Z, et non en 82.19Z. | 100% |
| 40 | 8299Z Autres activités de soutien aux entreprises n.c.a. | 7022Z Conseil pour les affaires et autres conseils de gestion | 5 | 33% | 62% | 0 | 4 / 2.1 | oui | Un libellé qui mentionne explicitement une activité d'apporteur d'affaires, de courtier ou de profession libérale se code en 82.99Z, et non en 70.22Z, sauf si le libellé précise une mission de conseil stratégique ou de gestion d'entreprise. | 100% |

## Erreurs de lecture du vérificateur

La notice justifie le code humain ; le vérificateur l'a mal lue. Rien à demander à RIAS.

| # | Code humain | Code lu | Paires | Part du code | Asymétrie | Moteur | Mis de côté | Contredit la notice | Règle candidate | Couverture |
|---|---|---|---|---|---|---|---|---|---|---|
| 37 | 7311Z Activités des agences de publicité | 7022Z Conseil pour les affaires et autres conseils de gestion | 5 | 16% | 71% | 0 | 0 / 2.1 | non | — | 0% |

_Version agrégée, sans aucun libellé (données soumises au secret statistique). La grille de revue avec exemples est produite en local (revue_rias.md)._
