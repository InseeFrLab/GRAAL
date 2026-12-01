# Conventions de codage APE : questions à la division RIAS

*Fiche de questions · 1er décembre 2026 · équipe GRAAL*

## En bref

En comparant les codes APE retenus par les annotateurs aux notes explicatives de la NAF rév. 2, nous avons relevé des écarts qui se répètent. Ils signalent des règles de codage appliquées en pratique mais écrites nulle part.

Nous les soumettons ici sous forme de **questions fermées**, pour que les experts RIAS les confirment, les corrigent ou les rejettent. Aucune de ces règles n'est utilisée aujourd'hui : rien n'entre dans la base des conventions sans votre validation.

**Ce que nous demandons :** cocher une réponse pour chaque question, et préciser la règle quand la réponse est « ça dépend ». Les questions sont classées par priorité. La partie 1 est la plus importante.

## D'où viennent ces questions

- **Données** : l'échantillon test de la campagne d'annotation 2024, soit 6 732 couples (libellé, code) codés en NAF rév. 2.
- **Méthode** : pour chaque libellé, un outil automatique lit les notes explicatives et en déduit un code. Dans 2 157 cas, ce code diffère du code retenu par l'annotateur. Nous n'avons gardé que les écarts qui reviennent au moins 5 fois entre les deux mêmes codes. Un modèle de langage a ensuite formulé la règle qui semble guider les annotateurs, et nous l'avons reprise sous forme de question.
- **Colonne « Cas »** : nombre de couples de l'échantillon concernés par l'écart.
- **Libellés** : cette fiche n'en contient aucun (secret statistique). Les exemples de chaque question peuvent vous être présentés en séance de travail, en interne.
- **Limite** : chaque libellé n'a été codé que par un annotateur. Une règle qui revient souvent peut donc aussi être une erreur répandue. C'est précisément ce que vous seuls pouvez trancher.

Pour chaque question, merci d'indiquer aussi si la réponse reste valable en **NAF 2025**.

---

## Partie 1. Désaccords entre annotateurs (prioritaire)

Pour ces activités, les notes explicatives orientent vers un code, mais les annotateurs en retiennent plusieurs autres selon les cas. Le problème n'est pas qu'une règle manque : les pratiques se contredisent. Il faut dire quel code retenir.

### 1.1 Sociétés holding et détention de participations : 184 cas

D'après les notes explicatives, ces unités relèvent de la **64.20Z** (*Activités des sociétés holding*). Les annotateurs les ont codées dans six codes différents :

| Code retenu par l'annotateur | Cas | Ce qui semble guider ce choix |
|---|---|---|
| 66.30Z Gestion de fonds | 63 | Le libellé parle d'acquisition ou de gestion de titres, valeurs mobilières, participations |
| 70.10Z Activités des sièges sociaux | 39 | Le libellé mentionne une « holding » ou une « prise de participation » |
| 68.20B Location de terrains et d'autres biens immobiliers | 34 | Le libellé associe participations et biens immobiliers |
| 64.30Z Fonds de placement et entités financières similaires | 21 | Détention passive de parts, notamment dans des sociétés d'exercice libéral (SEL) |
| 70.22Z Conseil pour les affaires et autres conseils de gestion | 14 | Prise ou gestion de participations |
| 82.11Z Services administratifs combinés de bureau | 13 | Holding ou prise de participations |

À noter : 63 des 76 couples codés en 66.30Z par les annotateurs dans l'échantillon relèvent de ce cas.

**Q1.** Pour une société dont l'objet est la prise, la détention ou la gestion de participations, quel code faut-il retenir ?
☐ 64.20Z dans tous les cas
☐ Un autre code dans tous les cas : ……
☐ Ça dépend. Critères (par exemple : animation du groupe, gestion pour compte de tiers, nature des participations, SEL) : ……

**Q2.** Une société qui détient à la fois des biens immobiliers et des participations relève-t-elle de la 68.20B ?
☐ Oui ☐ Non, de : …… ☐ Ça dépend : ……

### 1.2 Communication, contenus numériques et publicité : 38 cas

D'après les notes explicatives, ces activités relèvent de la **73.11Z** (*Activités des agences de publicité*). Les annotateurs ont retenu :

| Code retenu par l'annotateur | Cas | Ce qui semble guider ce choix |
|---|---|---|
| 70.21Z Conseil en relations publiques et communication | 24 | « Agence de communication », « community management », création, webmarketing |
| 58.14Z Édition de revues et périodiques | 7 | Création de contenus numériques, influence, rédaction web |
| 62.01Z Programmation informatique | 7 | Création de sites web, d'applications, de contenus numériques |

**Q3.** Une « agence de communication » ou une activité de « community management » se code-t-elle en 70.21Z plutôt qu'en 73.11Z ?
☐ Oui ☐ Non ☐ Ça dépend : ……

**Q4.** Un créateur de contenus ou un influenceur sur les réseaux sociaux se code-t-il en 58.14Z, en 73.11Z ou ailleurs ?
☐ 58.14Z ☐ 73.11Z ☐ Autre : ……

**Q5.** La création de sites web se code-t-elle en 62.01Z, même quand le libellé parle de marketing ou de communication ?
☐ Oui ☐ Non, en : …… ☐ Ça dépend : ……

---

## Partie 2. Conventions à confirmer

Ici, les annotateurs font le même choix de façon constante, alors que les notes explicatives orientent vers un autre code. La colonne « Moteur » indique combien de fois le moteur de règles de production avait déjà attribué le même code que l'annotateur. Un chiffre élevé suggère une règle déjà en place.

Pour chaque question, répondre Oui, Non ou Ça dépend (avec la précision). **Oui** veut dire que la règle est correcte et doit être écrite. **Non** veut dire que c'est une erreur à corriger dans les consignes.

### Immobilier

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q6 | Une société qui détient des biens immobiliers et les gère (sans préciser « pour compte de tiers ») se code-t-elle en **68.20B** plutôt qu'en 68.32A (*Administration d'immeubles*) ? | 35 | 20 |
| Q7 | Un objet social associant acquisition de biens immobiliers et gestion ou location se code-t-il en **68.20B** plutôt qu'en 68.10Z (*Marchands de biens*), même si l'achat-vente est cité en premier ? | 34 | 18 |
| Q8 | Une SCI dont l'objet porte sur « tous immeubles » ou « biens immobiliers » sans autre précision se code-t-elle en **68.20B** plutôt qu'en 68.20A (*Location de logements*), même si des logements sont mentionnés ? *(Voir aussi Q30, qui porte sur la même frontière dans l'autre sens.)* | 29 | 9 |
| Q9 | La location meublée (loueur en meublé, LMNP, location saisonnière ou de courte durée) se code-t-elle en **68.20A** plutôt qu'en 55.20Z (*Hébergement touristique*), sauf prestations para-hôtelières ? | 21 | 5 |
| Q10 | Une société qui acquiert, fait construire et gère des biens immobiliers, sans mention de vente, se code-t-elle en **68.20B** plutôt qu'en 41.10C (*Promotion immobilière*) ? | 8 | 6 |

### Bien-être, coaching, services personnels

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q11 | Les praticiens de bien-être et de thérapies non réglementées (naturopathe, sophrologue, hypnothérapeute, énergéticien…) se codent-ils en **96.09Z** plutôt qu'en 86.90F (*Santé humaine n.c.a.*), même quand le libellé parle de « thérapie » ? Où classer les **psychologues** ? | 47 | 3 |
| Q12 | Un « coach » ou une activité de « coaching » sans précision se code-t-il en **96.09Z** plutôt qu'en 85.51Z (*Enseignement sportif et de loisirs*) ? | 18 | 1 |
| Q13 | Massage bien-être, relaxation ou techniques manuelles, hors institut, spa ou centre de remise en forme : se codent-ils en **96.09Z** plutôt qu'en 96.04Z (*Entretien corporel*) ? | 5 | 0 |

### Nettoyage, petits travaux, aide à domicile

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q14 | « Homme toutes mains », « petit bricolage », petits travaux non qualifiés : se codent-ils en **81.21Z** plutôt qu'en 43.39Z (*Autres travaux de finition*) ? | 17 | 9 |
| Q15 | Nettoyage courant assorti de polyvalence (multiservices, bricolage, jardinage, conciergerie) : se code-t-il en **81.21Z** plutôt qu'en 81.10Z (*Activités combinées de soutien lié aux bâtiments*) ? | 17 | 7 |
| Q16 | « Homme toutes mains » ou « petit bricolage » : se code-t-il en **81.21Z** plutôt qu'en 95.29Z (*Réparation d'autres biens personnels*) ? | 8 | 1 |
| Q17 | « Aide ménagère », « aide à la personne » limitée aux tâches ménagères : se code-t-elle en **81.21Z** plutôt qu'en 88.10A (*Aide à domicile*) ? | 7 | 2 |
| Q18 | Le ménage à domicile chez des particuliers se code-t-il en **81.21Z** plutôt qu'en 96.09Z ? | 7 | 3 |

### Enseignement, culture, audiovisuel

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q19 | Une activité de formation ou de formateur sans précision du public se code-t-elle en **85.59B** (*Autres enseignements*) plutôt qu'en 85.59A (*Formation continue d'adultes*) ? | 31 | 1 |
| Q20 | DJ, animateur musical, discomobile en prestation événementielle : se codent-ils en **93.29Z** plutôt qu'en 90.01Z (*Arts du spectacle vivant*) ? | 11 | 8 |
| Q21 | Un libellé « artiste » ou « auteur » se code-t-il en **90.03B** plutôt qu'en 90.03A (*Arts plastiques*), même quand il cite peinture, sculpture ou dessin ? | 10 | 0 |
| Q22 | Une production vidéo pour des entreprises ou des réseaux sociaux, sans diffusion télévisée, se code-t-elle en **59.11B** plutôt qu'en 59.11A (*Production pour la télévision*) ? | 5 | 0 |

### Commerce, restauration, fabrication

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q23 | La fabrication de plats ou de pizzas, même vendus à emporter, livrés ou en ambulant, se code-t-elle en **10.85Z** plutôt qu'en 56.10C (*Restauration rapide*) ? | 8 | 0 |
| Q24 | Restaurant, crêperie ou pizzeria qui fait aussi de la vente à emporter ou de la livraison : se code-t-il en **56.10A** plutôt qu'en 56.10C ? | 7 | 1 |
| Q25 | L'achat-vente de voitures sans mention de concession se code-t-il en **45.20A** (*Entretien et réparation*) plutôt qu'en 45.11Z (*Commerce de voitures*) ? | 6 | 0 |
| Q26 | Un commerce de détail généraliste (« bazar », « tous produits ») sans lieu de vente précisé se code-t-il en **47.89Z** (*Éventaires et marchés*) plutôt qu'en 47.19B (*Magasin non spécialisé*) ? | 6 | 3 |
| Q27 | La fabrication artisanale ou sur mesure d'articles textiles sans autre précision se code-t-elle en **13.99Z** plutôt qu'en 13.92Z (*Articles textiles sauf habillement*) ? | 8 | 0 |

### Services aux entreprises

| # | Question | Cas | Moteur |
|---|---|---|---|
| Q28 | Conseil, audit, bilan ou étude en environnement ou efficacité énergétique : se codent-ils en **74.90B** plutôt qu'en 71.12B (*Ingénierie, études techniques*) ? | 10 | 0 |

Plusieurs questions de cette partie semblent contredire ce que dit la note explicative, en particulier Q11, Q12, Q19, Q21, Q23 et Q25. Si la pratique est confirmée, c'est la note qu'il faudrait compléter. Si elle ne l'est pas, ce sont les consignes d'annotation.

---

## Partie 3. Frontières à préciser

Pour ces couples de codes, les annotateurs vont tantôt dans un sens, tantôt dans l'autre. Ce n'est pas une convention mais une frontière floue : nous demandons le critère qui permet de trancher.

| # | Frontière | Cas (dans un sens / dans l'autre) | Question |
|---|---|---|---|
| Q29 | 47.91A *Vente à distance sur catalogue général* / 47.91B *Vente à distance sur catalogue spécialisé* | 30 / 14 | Pour un site de vente en ligne, quel critère sépare le général du spécialisé (nombre de familles de produits, autre) ? Quel code retenir quand le libellé ne dit pas ce qui est vendu ? |
| Q30 | 68.20A *Location de logements* / 68.20B *Location d'autres biens immobiliers* | 10 / 29 (cf. Q8) | Quel code retenir quand le libellé parle de location d'immeubles sans en préciser l'usage ? Une location « meublée » suffit-elle à retenir la 68.20A ? |
| Q31 | 49.41A *Fret interurbain* / 49.41B *Fret de proximité* | 8 / 6 | Quel code retenir par défaut pour un transport de marchandises sans précision de distance ? |
| Q32 | 70.22Z *Conseil pour les affaires* / 74.90B *Activités spécialisées diverses* | 9 / 4 | Un « conseil » ou un « accompagnement » dans un domaine spécialisé ou technique relève-t-il de la 70.22Z ou de la 74.90B ? |
| Q33 | 82.99Z *Autres soutiens aux entreprises* / 70.22Z *Conseil pour les affaires* | 9 / 3 | Apporteur d'affaires, courtier hors finance et assurance : 82.99Z ou 70.22Z ? |
| Q34 | 82.11Z *Services administratifs combinés* / 82.19Z *Soutien de bureau spécialisé* | 7 / 7 | Un prestataire de secrétariat ou d'assistance administrative générale relève-t-il de la 82.11Z ou de la 82.19Z ? |

---

## Suites

1. **Retour écrit** : vous cochez les réponses, ou vous répondez directement dans ce document.
2. **Séance courte (environ 1 h)** pour les questions de la partie 1 et celles qui appellent un « ça dépend », avec les exemples de libellés.
3. **Mise en forme** des réponses dans la base des conventions : la règle, des exemples et contre-exemples, la source (« validation RIAS ») et la date.
4. **Mesure de l'apport** : les règles validées seront testées sur une partie de l'échantillon mise de côté dès le départ, qui n'a servi à formuler aucune question. Le résultat vous sera communiqué.

Si d'autres sources écrivent déjà certaines de ces règles (tables du moteur de règles, consignes d'annotation, supports de formation), il suffit de nous les indiquer : la question correspondante tombe.
