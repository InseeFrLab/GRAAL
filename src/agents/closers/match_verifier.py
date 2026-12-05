"""Juge si un code peut être celui d'un libellé d'activité, et cherche mieux.

L'agent ne répond plus seulement « oui / non » sur la paire qu'on lui tend : il note
la correspondance, va chercher le meilleur code concurrent, note celui-là aussi, et
ne tranche qu'ensuite. Le verdict binaire reste la sortie qu'on consomme, mais il
devient la conclusion d'une comparaison au lieu d'être une impression sur un code
isolé — c'est la seule façon d'avoir une réponse à « aucun autre code ne ferait-il
mieux ? », question à laquelle un agent qui ne voit qu'un code ne peut pas répondre.

Trois choix guident tout le reste de ce module :

- **Il faut une alternative à chaque appel, même quand le code convient.** Demander
  une alternative seulement en cas de rejet en fait une justification après coup :
  le modèle décide d'abord, puis se cherche un coupable. Toujours l'exiger inverse
  la charge — il doit avoir regardé ailleurs *avant* de valider, et `alternative_score`
  dit noir sur blanc ce que cet ailleurs valait. Le coût est quelques tokens ; le
  bénéfice est qu'un `is_match=true` signifie « j'ai comparé » et non « je n'ai rien
  vu ».
- **Trois entrées, trois rôles.** Le résumé de la nomenclature (dans les
  instructions, donc préfixe stable et mis en cache par vLLM d'un appel à l'autre)
  dit quels codes existent ; la notice du code jugé, mise dans le prompt, dit ce que
  *celui-là* couvre ; l'outil `get_notices` (cf. Graph.get_notice_tools) sert à lire
  la notice des candidats que le résumé a fait remonter. C'est le minimum qui permet
  de proposer une alternative défendable, et rien de plus : un seul outil, en batch,
  pour que l'exploration tienne en un tour de dialogue (cf. get_max_turns).
- **Le verdict est binaire, mais son incertitude ne l'est pas**, et `is_match_score`
  (auto-déclaré par le modèle) mesure mal cette incertitude. `p_match` la lit là où
  elle est réellement : la distribution des logprobs sur l'unique token `true`/`false`
  généré (cf. `p_match_from_logprobs`). Gratuite — aucun token supplémentaire — et
  calibrable a posteriori : un seuil sur `p_match` transforme un point de
  fonctionnement unique en une courbe ROC.

Le raisonnement du modèle est activé (cf. get_model_settings) : chercher un meilleur
code dans 1059 positions n'est pas la même tâche que valider une paire, et elle ne
tient pas dans l'explication de 50 mots qu'on affiche à l'annotateur. Ce qui coûte du
temps est donc borné explicitement — longueur du raisonnement demandée dans les
instructions, `max_tokens` en filet — parce que cet agent tourne sur des centaines de
milliers de lignes de production et qu'une seconde de plus par ligne s'y compte en
heures.
"""

import asyncio
import json
import logging
import math
import os
import functools
import re
from contextvars import ContextVar
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field, create_model

from agents import FunctionTool, OpenAIChatCompletionsModel, Runner, StopAtTools
from agents.model_settings import ModelSettings
from src.agents.base_agent import BaseAgent, client, count_tool_calls
from src.neo4j_graph.build_nace_summary import build_summary_text
from src.neo4j_graph.graph import Graph
from src.nomenclature import NOMENCLATURE

if TYPE_CHECKING:
    from src.agents.closers.explore import SkillLibrary
    from src.guidelines.index import GuidelineContext, GuidelineIndex, GuidelineProvider

logger = logging.getLogger(__name__)

# Le modèle paie chaque mot d'explication en latence (c'est l'essentiel de ce qu'il
# décode une fois son raisonnement terminé) et l'annotateur le paie en lecture. Une
# justification qui oppose le code jugé et l'alternative en citant un critère de
# notice tient dans cette limite.
MAX_EXPLANATION_WORDS = 50

# Longueur visée du bloc <think>, en mots — une consigne, et rien de plus. Mesuré :
# ce modèle raisonne 1 500 à 2 000 mots sur cette tâche quoi qu'on lui demande. Les
# consignes plus dures font pire, pas mieux (« 3 phrases maximum » double le
# raisonnement : le modèle se met à compter ses phrases), et l'endpoint ignore les
# réglages serveur qui fixeraient un budget (`chat_template_kwargs.thinking_budget`,
# `reasoning_effort` : réponses identiques au token près). La consigne reste parce
# qu'elle ne coûte rien, mais le seul levier réel sur le temps d'inférence de cet
# agent est `enable_thinking` (cf. get_model_settings), qui est tout ou rien.
MAX_REASONING_WORDS = 120

# Plafond dur de tokens décodés (raisonnement + JSON). Il ne raccourcit pas le cas
# moyen — rien ne le raccourcit, cf. MAX_REASONING_WORDS — mais il borne la queue :
# sans lui, un libellé qui fait boucler le raisonnement coûte le temps d'une dizaine
# de lignes normales. Réglé au-dessus de la plus longue réponse observée (4 506 tokens
# sur un échantillon de mise au point, médiane ≈ 2 300) parce qu'une troncature n'est
# pas une réponse courte : le bloc <think> précède le JSON, donc un décodage coupé en
# plein raisonnement ne rend aucun JSON du tout — la ligne est rejouée, puis
# abandonnée, et on a payé le plafond deux fois pour rien.
MAX_OUTPUT_TOKENS = 6000

# Niveau le plus fin du résumé de nomenclature injecté dans les instructions : la
# nomenclature entière, codes terminaux compris. Un résumé tronqué aux niveaux hauts
# coûterait moins de tokens mais ne permettrait pas de nommer une alternative
# *terminale*, qui est précisément ce qu'on demande.
SUMMARY_MAX_LEVEL = 5

# Écart de score à partir duquel l'alternative l'emporte, et plancher en-dessous
# duquel le code jugé est déclaré incompatible. Les deux sont écrits dans le prompt
# plutôt que appliqués en Python après coup : c'est la cohérence entre les scores et
# le booléen qu'on veut obtenir du modèle, et un `is_match` recalculé en Python
# masquerait justement les cas où il ne l'obtient pas.
ALTERNATIVE_WINS_MARGIN = 20
INCOMPATIBLE_BELOW = 40

# Le token booléen à lire dans les logprobs est celui qui suit immédiatement la clé
# `"is_match"` du JSON final. Cherché sur le texte reconstitué token à token, pas sur
# la chaîne finale : c'est la position dans la séquence de tokens qui nous intéresse.
# La clé voisine `"is_match_score"` ne peut pas être confondue avec elle — le guillemet
# fermant fait partie du motif. Deux écritures : JSON (`"is_match": true`, sortie
# structurée, et appels d'outil de qwen3-6) et XML (`<parameter=is_match>\ntrue`, appels
# d'outil de qwen4) ; le `>` joue pour la seconde le rôle du guillemet fermant.
_IS_MATCH_KEY = re.compile(r'(?:"is_match"\s*:|<parameter=is_match>)\s*$')

# Comment le modèle rend son verdict (cf. MatchVerifier, paramètre `mode`).
#
# - `json` : sortie structurée (`output_type`), le réglage historique. Le SDK envoie
#   alors un `response_format` JSON strict à *chaque* tour, et vLLM contraint toute la
#   réponse à ce schéma : le modèle ne peut pas émettre d'appel d'outil, `get_notices`
#   est déclaré mais inatteignable (vérifié sur l'endpoint : 0 appel sur 4 avec
#   `response_format`, 4 sur 4 sans, sur un prompt qui exige l'outil).
# - `tool_verdict` : le verdict est lui-même un outil (`soumettre_verdict`, dont les
#   paramètres sont MatchAssessment) et `tool_choice="required"` : chaque réponse est
#   un appel d'outil, au format garanti par le décodage guidé, et le modèle choisit
#   entre lire des notices et conclure.
# - `second_pass` : `json`, puis, si le verdict est serré (écart de scores sous
#   ALTERNATIVE_WINS_MARGIN), un second appel `json` avec la notice de l'alternative
#   dans le prompt. La lecture de notice est décidée par une règle, plus par le modèle.
# - `explore` : comme `tool_verdict` (verdict par outil, `tool_choice="required"`),
#   mais avec de quoi naviguer dans les notices sur plusieurs tours : recherche dans
#   les notices, codes voisins, et, s'ils sont fournis, consignes SIRENE et skills de
#   codage (cf. src.agents.closers.explore).
VerifierMode = Literal["json", "tool_verdict", "second_pass", "explore"]
VERIFIER_MODES: tuple[str, ...] = ("json", "tool_verdict", "second_pass", "explore")
# Modes où le verdict passe par l'outil de verdict.
TOOL_MODES: tuple[str, ...] = ("tool_verdict", "explore")
# Tours du mode `explore` : jusqu'à EXPLORE_MAX_TURNS - 1 rondes d'outils, puis le
# verdict. Avec qwen4 (~4 s par tour), 8 tours bornent la ligne vers 30 s.
EXPLORE_MAX_TURNS = 8

VERDICT_TOOL_NAME = "soumettre_verdict"

# Comment présenter les consignes SIRENE retrouvées pour un libellé (cf.
# src.guidelines). Le modèle doit savoir quel poids leur donner, sans quoi il en
# décide seul : `authoritative` dit qu'elles priment sur la notice pour départager des
# codes voisins (c'est leur rôle : conventions et codes par défaut que la notice ne
# tranche pas) ; `neutral` les donne pour information. Les deux rappellent qu'elles
# sont retrouvées automatiquement et peuvent être hors sujet.
GUIDELINE_FRAMINGS = {
    "authoritative": (
        "Consignes de gestion SIRENE retrouvées automatiquement pour ce libellé. Elles "
        "peuvent ne pas le concerner : ne t'en sers que si elles traitent de cette "
        "activité. Quand elles la traitent, elles font foi sur la notice pour choisir "
        "entre des codes voisins (conventions de codage, code par défaut, cas particuliers)."
    ),
    "neutral": (
        "Pour information, extrait des consignes de gestion SIRENE retrouvé "
        "automatiquement pour ce libellé. Il peut ne pas concerner cette activité."
    ),
}
# Bonus de classement minimal pour chercher la fiche de l'alternative (second appel du
# mode `second_pass`) : la recherche reste guidée par le libellé, le bonus fait remonter
# une fiche qui parle du code concurrent plutôt que la même fiche une seconde fois.
ALTERNATIVE_GUIDELINE_BONUS = 0.05

# Logprobs de chaque réponse du modèle pendant un appel `tool_verdict`. Le SDK ne les
# garde que sur un message texte (OpenAIChatCompletionsModel._attach_logprobs_to_output),
# et la réponse finale est ici un appel d'outil : sans cette capture, `p_match`
# serait perdue. Une ContextVar plutôt qu'un attribut, parce que les lignes tournent
# concurremment sur le même agent.
_CAPTURED_LOGPROBS: ContextVar[list | None] = ContextVar("captured_logprobs", default=None)


class _LogprobCapturingModel(OpenAIChatCompletionsModel):
    """Le modèle Chat Completions du SDK, qui garde en plus les logprobs bruts.

    S'appuie sur `_fetch_response`, une méthode privée du SDK (openai-agents 0.22) :
    à revérifier à chaque montée de version, le test de `p_match` en mode
    `tool_verdict` (tests/test_match_verifier_modes.py) échoue si elle change.
    """

    async def _fetch_response(self, *args, **kwargs):
        response = await super()._fetch_response(*args, **kwargs)
        sink = _CAPTURED_LOGPROBS.get()
        if sink is not None and not kwargs.get("stream"):
            choice = response.choices[0] if response.choices else None
            if choice is not None and choice.logprobs is not None:
                sink.append(choice.logprobs.content)
        return response


def _is_match_description(margin: int, incompatible_below: int) -> str:
    if margin <= 0:
        wins = "l'alternative fait au moins aussi bien (alternative_score ≥ match_score)"
    else:
        wins = (
            "l'alternative fait nettement mieux (alternative_score dépasse match_score "
            f"d'au moins {margin} points)"
        )
    return (
        "true si le code jugé reste un codage acceptable de "
        f"{NOMENCLATURE.item_this}, "
        f"false s'il est incompatible (match_score < {incompatible_below}) ou si {wins}."
    )


class MatchAssessment(BaseModel):
    """Exactement ce que le modèle génère — rien d'autre n'a sa place ici.

    Un champ présent dans ce schéma est un champ que le modèle doit remplir : lui
    demander de ne pas remplir un champ de comptabilité interne (« do not fill this
    in ») ne marche pas, il le remplit quand même, et le decoding guidé lui fait
    parfois déborder du bruit dans les champs voisins. Ce qui se calcule en Python
    après l'appel vit donc dans MatchVerificationResult, que le modèle ne voit jamais.

    L'ordre des champs — explication, scores, verdict — est celui qu'on demande, et la
    raison en est classique : un modèle qui écrit `is_match` en premier passe le reste
    de la réponse à le justifier. Mais c'est un voeu, pas une garantie. Le décodage
    guidé de l'endpoint (vLLM) ne respecte pas l'ordre des propriétés du schéma : sur
    un même prompt on voit sortir `explanation` en tête, ou `alternative_score`, ou
    `match_score`. C'est l'une des raisons d'activer le raisonnement (cf.
    MatchVerifier.get_model_settings) : le bloc <think>, lui, précède toujours le JSON,
    et fait le travail que l'ordre des champs ne fait plus.

    Les scores sont des entiers en pourcentage plutôt que des flottants sur [0, 1] :
    moins de tokens décodés, et une échelle sur laquelle le modèle est nettement moins
    grégaire (la moitié des flottants auto-déclarés valent 0.9).
    """

    explanation: str = Field(
        description=f"Justification globale en {MAX_EXPLANATION_WORDS} mots maximum. "
        "Elle oppose le code jugé et "
        "l'alternative en s'appuyant sur un élément concret de leurs notices (critère qui "
        "correspond, exclusion qui contredit) — jamais l'annonce d'une vérification à "
        "venir."
    )
    match_score: int = Field(
        description="Correspondance entre le libellé et le code jugé, en pourcentage. 100 "
        f"= {NOMENCLATURE.item_described} est en plein dans le champ du code ; 50 = le "
        "libellé est compatible mais trop vague ou partiellement couvert ; 0 = la notice "
        f"l'exclut explicitement ou {NOMENCLATURE.item_core} est hors du champ du code.",
        ge=0,
        le=100,
    )
    alternative_code: str = Field(
        description="Le code terminal de la nomenclature, différent du code jugé, qui "
        f"correspondrait le mieux à {NOMENCLATURE.item_this}. Toujours rempli, y compris "
        "quand le code jugé convient : c'est le meilleur concurrent, pas un remplaçant. "
        f"Format exact du résumé de la nomenclature (ex: {NOMENCLATURE.example_code})."
    )
    alternative_score: int = Field(
        description="Correspondance entre le libellé et alternative_code, en pourcentage, "
        "sur la même échelle que match_score.",
        ge=0,
        le=100,
    )
    is_match: bool = Field(
        description=_is_match_description(ALTERNATIVE_WINS_MARGIN, INCOMPATIBLE_BELOW)
    )
    is_match_score: int = Field(
        description="Netteté de ce verdict, en pourcentage : 100 quand l'un des deux codes "
        "domine largement l'autre, 50 quand les deux scores sont à égalité et que le "
        "verdict aurait pu basculer. C'est l'écart entre match_score et alternative_score "
        "qui le gouverne, pas ton assurance générale.",
        ge=0,
        le=100,
    )


@functools.cache
def assessment_model(margin: int, incompatible_below: int) -> type[MatchAssessment]:
    """Le schéma de sortie pour une règle de décision donnée : MatchAssessment
    lui-même pour la règle par défaut (prompt inchangé), sinon une copie dont seule la
    description de `is_match` change, pour que schéma et instructions disent la même
    règle."""
    if (margin, incompatible_below) == (ALTERNATIVE_WINS_MARGIN, INCOMPATIBLE_BELOW):
        return MatchAssessment
    return create_model(
        "MatchAssessment",
        __base__=MatchAssessment,
        is_match=(bool, Field(description=_is_match_description(margin, incompatible_below))),
    )


class MatchVerificationResult(MatchAssessment):
    """Le verdict du modèle, plus ce que Python sait de l'appel qui l'a produit.

    Type de retour de MatchVerifier ; hérite des champs générés et y ajoute ce qui est
    attaché après coup — jamais demandé au modèle (cf. MatchAssessment).
    """

    p_match: float | None = Field(
        default=None,
        description="P(is_match = true) lue dans les logprobs du token booléen généré "
        "(cf. p_match_from_logprobs). None si l'endpoint n'a pas renvoyé de logprobs.",
    )
    tool_call_count: int | None = None
    tools_used: list[str] | None = Field(
        default=None,
        description="Outils de lecture appelés, dans l'ordre (modes à outils). Les "
        "skills chargés y figurent sous la forme `charger_skill:<nom>`.",
    )
    attempt_count: int | None = None
    escalated: bool | None = Field(
        default=None,
        description="Vérificateur en cascade (cf. src.agents.closers.cascade) : le verdict "
        "vient-il du second vérificateur ? None hors cascade.",
    )
    second_pass: bool | None = Field(
        default=None,
        description="Mode `second_pass` : le verdict vient-il du second appel (notice de "
        "l'alternative lue) ? None dans les autres modes.",
    )
    guideline_fiches: list[str] | None = Field(
        default=None,
        description="Fiches de consignes montrées au modèle (identifiants), pour le code "
        "jugé puis, en second passage, pour l'alternative. None sans fiches.",
    )
    guideline_score: float | None = Field(
        default=None,
        description="Similarité (brute) entre le libellé et la première fiche montrée.",
    )

    def __str__(self):
        return self.model_dump_json()


class MatchVerificationInput(BaseModel):
    activity: str = Field(description="The textual label of the activity to verify")
    # Field order matches generation order for structured output (cf. base_agent.py):
    # the explanation is asked for before the code it justifies, so the model's
    # reasoning can actually inform the choice instead of just rationalizing one it
    # already committed to a few tokens earlier.
    proposed_explanation: str | None = Field(
        default=None,
        description="The explanation provided for the proposed code, if any (absent for a "
        "raw ground-truth label with no accompanying model rationale)",
    )
    code: str = Field(description="The code that has been associated with the activity")
    proposed_confidence: float | None = Field(
        default=None,
        description="The confidence level of the proposed match, between 0 and 1, if any",
        ge=0,
        le=1,
    )
    tool_call_count: int | None = Field(
        default=None,
        description="Do not fill this in — populated automatically after the call completes.",
    )
    attempt_count: int | None = Field(
        default=None,
        description="Do not fill this in — populated automatically after the call completes.",
    )


def _output_logprobs(result):
    """Logprobs du dernier message généré d'un `Runner.run`, ou None."""
    for response in reversed(result.raw_responses):
        for item in reversed(response.output):
            for content in getattr(item, "content", None) or []:
                logprobs = getattr(content, "logprobs", None)
                if logprobs:
                    return logprobs
    return None


def p_match_from_logprobs(result) -> float | None:
    """P(is_match = true) lue sur l'unique token booléen de la réponse.

    Le modèle décode exactement un token pour `is_match`, et l'endpoint renvoie la
    distribution des alternatives à cette position : la probabilité du verdict s'y lit
    directement, sans rien demander au modèle ni décoder un token de plus — là où
    `is_match_score`, qu'on lui demande, mesure surtout sa propension à écrire 90.

    Renormalisée sur {true, false} : les autres candidats à cette position sont des
    artefacts du decoding guidé (espaces, tabulations, amorces de clé), pas des
    verdicts. Renvoie None si aucun token booléen n'est identifiable (pas de logprobs
    renvoyés par l'endpoint), et 0.0 ou 1.0 si l'alternative est tombée hors des
    `top_logprobs` demandés — un plancher dû à la troncature, pas une certitude.

    Le token retenu est le dernier qui suit la clé `"is_match"` : le modèle raisonne
    avant de répondre (cf. get_model_settings), donc les logprobs couvrent aussi son
    bloc <think>, où un booléen peut très bien apparaître au milieu d'un brouillon de
    JSON.
    """
    return p_match_from_token_logprobs(_output_logprobs(result))


def p_match_from_token_logprobs(logprobs) -> float | None:
    """P(is_match = true) lue dans une séquence de logprobs de tokens (cf.
    p_match_from_logprobs). Prend aussi bien les logprobs du SDK que ceux, bruts, de
    l'API Chat Completions (mêmes attributs `token`, `logprob`, `top_logprobs`) : en
    mode `tool_verdict`, le booléen est dans les arguments de l'appel d'outil."""
    if not logprobs:
        return None

    text = ""
    boolean_token = None
    for token_logprob in logprobs:
        if _IS_MATCH_KEY.search(text):
            boolean_token = token_logprob
        text += token_logprob.token
    if boolean_token is None:
        return None

    p_true = p_false = 0.0
    # `top_logprobs` inclut le token effectivement émis ; le fallback couvre un
    # endpoint qui renverrait les logprobs sans les alternatives.
    for alternative in boolean_token.top_logprobs or [boolean_token]:
        if alternative.token.strip().lower() == "true":
            p_true += math.exp(alternative.logprob)
        elif alternative.token.strip().lower() == "false":
            p_false += math.exp(alternative.logprob)
    if p_true + p_false == 0:
        logger.warning(f"No boolean candidate in logprobs for token {boolean_token.token!r}")
        return None
    return p_true / (p_true + p_false)


class MatchVerifier(BaseAgent):
    def __init__(
        self,
        graph: Graph,
        enable_thinking: bool = True,
        summary_max_level: int | None = None,
        mode: VerifierMode = "json",
        guidelines: "GuidelineProvider | None" = None,
        margin: int = ALTERNATIVE_WINS_MARGIN,
        incompatible_below: int = INCOMPATIBLE_BELOW,
        fiche_index: "GuidelineIndex | None" = None,
        skills: "SkillLibrary | None" = None,
        explore_turns: int = EXPLORE_MAX_TURNS,
        skill_hints: bool = False,
    ):
        if mode not in VERIFIER_MODES:
            raise ValueError(f"mode inconnu : {mode!r} (attendu : {', '.join(VERIFIER_MODES)})")
        # Lus par get_model_settings/get_instructions, que super().__init__ appelle.
        self.enable_thinking = enable_thinking
        self.mode = mode
        # Consignes SIRENE à montrer avec la notice (cf. src.guidelines.index) ; sans
        # elles, le prompt est inchangé au caractère près.
        self.guidelines = guidelines
        # Règle de décision dite au modèle (instructions et schéma). Par défaut, le
        # bénéfice du doute (cf. ALTERNATIVE_WINS_MARGIN) ; une règle plus stricte ne
        # sert qu'à l'évaluer, et seulement en sortie structurée.
        if (margin, incompatible_below) != (ALTERNATIVE_WINS_MARGIN, INCOMPATIBLE_BELOW) and (
            mode in TOOL_MODES
        ):
            raise ValueError("règle de décision non standard : modes json et second_pass seulement")
        if (fiche_index is not None or skills is not None) and mode != "explore":
            raise ValueError("consignes à la demande et skills : mode explore seulement")
        # Outils du mode `explore` (cf. get_tools) : la recherche par mots lit toutes
        # les notices une fois, à la construction.
        self.fiche_index = fiche_index
        self.skills = skills
        self.explore_turns = explore_turns
        # Signaler dans le message les skills qui citent le code jugé
        if skill_hints and skills is None:
            raise ValueError("skill_hints sans skills")
        self.skill_hints = skill_hints
        self.notice_search = None
        if mode == "explore":
            from src.agents.closers.explore import NoticeSearch

            self.notice_search = NoticeSearch.from_graph(graph)
        self.margin = margin
        self.incompatible_below = incompatible_below
        # Le résumé est lu dans Neo4j à la construction, pas dans le fichier texte de
        # build_nace_summary.py comme SummaryAgenticClassifier : le vérificateur a de
        # toute façon besoin de la base (c'est elle qui lui donne les notices), et un
        # fichier généré absent — il est gitignoré — ferait échouer un agent qui, lui,
        # tourne en production.
        level = SUMMARY_MAX_LEVEL if summary_max_level is None else summary_max_level
        self.summary = build_summary_text(graph.get_summary_tree(level), level)
        super().__init__(graph)
        if mode in TOOL_MODES:
            # Même agent, sans sortie structurée : le verdict passe par un outil, et
            # l'appel de cet outil termine la boucle (StopAtTools). `reset_tool_choice`
            # à False, sinon le SDK repasse en `auto` après la lecture des notices et le
            # modèle pourrait conclure en texte libre.
            self.agent = self.agent.clone(
                output_type=None,
                tools=[*self.tools, _verdict_tool()],
                model=_LogprobCapturingModel(
                    model=os.environ["GENERATION_MODEL"], openai_client=client
                ),
                tool_use_behavior=StopAtTools(stop_at_tool_names=[VERDICT_TOOL_NAME]),
                reset_tool_choice=False,
            )

    def get_agent_name(self) -> str:
        return "MatchVerifier Agent"

    def get_tools(self):
        """Le seul outil utile ici : lire la notice de codes candidats, en batch.

        Les cinq outils de navigation du graphe sont ceux d'un agent qui découvre la
        hiérarchie ; celui-ci l'a entière dans ses instructions. Ce qui lui manque
        quand un code du résumé lui fait de l'oeil, c'est la notice de ce code — ses
        inclusions, et surtout ses exclusions, qui sont l'endroit où se tranchent les
        cas limites. `get_notices` la lui donne pour plusieurs codes d'un coup, ce qui
        rend l'exploration possible sans la rendre lente : avec le raisonnement activé,
        un tour de dialogue de plus, c'est un bloc <think> de plus, donc le temps de la
        ligne doublé (cf. Graph.get_notice_tools et get_max_turns).

        À noter : en mode `json` (le réglage historique), l'outil est déclaré mais
        **inatteignable**. Le `response_format` que le SDK envoie avec la sortie
        structurée contraint toute la réponse au schéma JSON, et le modèle ne peut pas
        émettre d'appel d'outil (cf. VerifierMode). Les zéro appels observés sur les
        lignes de mise au point ne disaient donc rien de son jugement. En mode
        `tool_verdict`, le verdict passe lui-même par un outil et `get_notices`
        redevient utilisable.
        """
        if self.mode == "explore":
            from src.agents.closers.explore import make_explore_tools

            return make_explore_tools(self.graph, self.notice_search, self.fiche_index, self.skills)
        return self.graph.get_notice_tools()

    def get_max_turns(self) -> int:
        """Deux tours : une ronde d'outils, puis la réponse.

        Un tour (l'ancien réglage, sans outil) rendrait l'outil inutilisable. Mais un
        budget large — le `MAX_TURNS` global de 15 — serait ici bien pire qu'une simple
        latitude inutile : le raisonnement étant activé, *chaque* tour décode son propre
        bloc <think> de quelque 2 500 tokens, soit une quinzaine de secondes. Un tour de
        plus ne coûte pas un aller-retour réseau, il double le temps de la ligne, et
        trois tours dépasseraient le timeout client de 60 s (cf. base_agent.py).

        Deux, donc, et c'est pour cela que `get_notices` prend une *liste* de codes :
        le modèle n'a droit qu'à une seule ronde, mais il peut y demander toutes les
        notices qu'il veut. Un modèle qui tenterait quand même un second appel d'outil
        fait échouer la ligne (MaxTurnsExceeded) plutôt que de la faire traîner — un
        échec bruyant et rejoué une fois par l'éval, ce qui est le bon compromis tant
        que le cas reste rare.

        En mode `tool_verdict`, le verdict est lui-même un appel d'outil, donc un tour :
        lecture des notices puis verdict en font deux, et le troisième laisse au modèle
        une seconde lecture plutôt que de faire échouer la ligne. C'est à mesurer
        (`tool_call_count`) : s'il s'en sert souvent, la ligne coûte trois blocs <think>.
        """
        if self.mode == "explore":
            return self.explore_turns
        return 3 if self.mode == "tool_verdict" else 2

    def get_model_settings(self) -> ModelSettings:
        """Logprobs demandés, raisonnement activé, longueur plafonnée.

        `top_logprobs` : la distribution à la position du token `true`/`false`, d'où
        `p_match` est tirée (cf. p_match_from_logprobs). Gratuit : les logprobs portent
        sur des tokens de toute façon décodés.

        `enable_thinking=True` : c'est un renversement du réglage précédent, et ce qui
        l'a renversé est le changement de tâche. Tant que l'agent ne faisait que valider
        une paire, le bloc <think> refaisait à perte le travail que le champ
        `explanation`, généré avant le verdict, faisait déjà — d'où sa désactivation.
        Chercher le meilleur concurrent parmi un millier de positions, décider s'il faut
        en lire les notices, puis comparer deux codes chiffres à l'appui, ne tient pas
        dans une explication de quelques dizaines de mots destinée à un humain : ce
        travail-là a besoin d'un brouillon, et le brouillon a besoin d'être jeté.

        `max_tokens` : le filet qui borne la queue de distribution (cf.
        MAX_OUTPUT_TOKENS) — raisonnement et JSON confondus, puisque c'est le total
        décodé qui se paie en secondes.
        """
        settings = {
            "temperature": 0,
            "top_logprobs": 5,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if not self.enable_thinking:
            settings["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if self.mode == "tool_verdict":
            # Toute réponse est un appel d'outil, un seul à la fois : lire des notices
            # *puis* conclure, pas les deux dans la même réponse (un verdict écrit à
            # côté de la demande de notices ne les aurait pas lues).
            settings["tool_choice"] = "required"
            settings["parallel_tool_calls"] = False
        elif self.mode == "explore":
            # Plusieurs lectures dans le même tour : le budget est en tours, pas en
            # appels. Le verdict, lui, est demandé seul (cf. explore_instructions).
            settings["tool_choice"] = "required"
            settings["parallel_tool_calls"] = True
        else:
            # Sortie structurée : selon le serveur, `response_format` empêche ou non les
            # appels d'outil. Avec qwen3-6-35b-moe il les empêchait (le mode `json` n'a
            # jamais lu de notice) ; qwen4-35b-moe, lui, appelle get_notices en boucle
            # malgré le schéma et épuise les tours. `none` fixe le comportement
            # historique quel que soit le serveur : lire des notices, c'est `tool_verdict`.
            settings["tool_choice"] = "none"
        return ModelSettings(**settings)

    def get_instructions(self) -> str:
        """Le rôle, la nomenclature entière, et les règles de lecture d'un libellé.

        Tout ce qui ne dépend pas de la ligne jugée vit ici plutôt que dans le prompt :
        les instructions sont identiques d'un appel à l'autre, donc vLLM les garde en
        cache de préfixe et les ~21 000 tokens du résumé ne se paient qu'une fois pour
        tout un run, au lieu d'une fois par ligne.
        """
        return f"""
        Tu es un expert de la nomenclature {NOMENCLATURE.name}. Ton travail est d'auditer des
        couples ({NOMENCLATURE.label_kind}, code) : dire si le code tient, et surtout dire
        quel autre code aurait pu faire mieux.

        Voici la nomenclature complète, code et nom de chaque position :

        {self.summary}

{self._tools_paragraph()}

{NOMENCLATURE.reading_rules}

        Comment trancher :
        - `match_score` note le code jugé, `alternative_score` note le meilleur
          concurrent que tu aies trouvé. Cherche vraiment ce concurrent : propose-le à
          chaque fois, même quand le code jugé est manifestement bon, pour être sûr
          qu'aucun autre code ne correspond mieux.
{self._decision_rule()}

        Raisonne avant de répondre, mais brièvement : {MAX_REASONING_WORDS} mots de
        réflexion au maximum, le temps de repérer les candidats, d'en lire les notices
        s'il le faut, et de comparer. Tu es appelé sur des centaines de milliers de
        libellés.
        """ + (
            f"""
        Tu ne réponds que par des appels d'outil : `get_notices` pour lire des notices,
        puis `{VERDICT_TOOL_NAME}` pour rendre ton verdict. Ce dernier appel est ta
        réponse finale.
        """
            if self.mode == "tool_verdict"
            else ""
        )

    def _tools_paragraph(self) -> str:
        if self.mode == "explore":
            from src.agents.closers.explore import explore_instructions

            return explore_instructions(
                self.explore_turns,
                self.fiche_index is not None,
                self.skills,
                VERDICT_TOOL_NAME,
                self.skill_hints,
            )
        return """        Ce résumé ne donne que le code et le nom : il ne contient pas les notices
        officielles (inclusions, exclusions, règle d'affectation). L'outil
        `get_notices` te donne la notice de plusieurs codes d'un seul appel. Tu n'y as
        droit qu'une fois, alors demande tous tes candidats dans le même appel. Sers-t'en
        quand, et seulement quand, la notice déciderait : si ton alternative te paraît
        aussi bonne que le code jugé — moins de 20 points d'écart — lis sa notice
        avant de trancher, car c'est dans les exclusions que se règlent ces cas-là. Si
        l'écart est franc, conclus directement. La notice du code jugé, elle, t'est déjà
        donnée dans le message : ne la redemande jamais."""

    def _decision_rule(self) -> str:
        if (self.margin, self.incompatible_below) == (ALTERNATIVE_WINS_MARGIN, INCOMPATIBLE_BELOW):
            return f"""        - Le code jugé garde le bénéfice du doute : tu ne le rejettes que si sa notice
          le rend incompatible avec {NOMENCLATURE.item_the} (match_score < {INCOMPATIBLE_BELOW}) ou
          si l'alternative le dépasse d'au moins {ALTERNATIVE_WINS_MARGIN} points. À
          scores voisins, `is_match` reste true."""
        if self.margin <= 0:
            wins = "si l'alternative fait au moins aussi bien que lui"
        else:
            wins = f"si l'alternative le dépasse d'au moins {self.margin} points"
        return f"""        - Le code jugé n'a pas le bénéfice du doute : tu le rejettes si sa notice le
          rend incompatible avec {NOMENCLATURE.item_the} (match_score < {self.incompatible_below}) ou
          {wins}. Un code seulement plausible, quand un autre décrit mieux
          l'activité, n'est pas un codage acceptable."""

    def get_output_type(self):
        return assessment_model(self.margin, self.incompatible_below)

    def wrap_output(self, model_output, result) -> MatchVerificationResult:
        return MatchVerificationResult(
            **model_output.model_dump(), p_match=p_match_from_logprobs(result)
        )

    def build_prompt(
        self,
        match_verification_input: MatchVerificationInput,
        extra_notices: dict[str, str] | None = None,
        guideline: "GuidelineContext | None" = None,
        alternative_guideline: "GuidelineContext | None" = None,
    ) -> str:
        """Construire le prompt pour l'agent de vérification de correspondance.

        Ne dit jamais d'où vient le code. Le même prompt sert à juger un label de
        référence et la proposition d'un classifieur, et l'origine n'est pas un
        argument : annoncer une vérité terrain invite à la valider, annoncer une
        proposition de modèle invite à la corriger. Seule l'explication qui accompagne
        éventuellement le code est montrée — c'est un raisonnement à évaluer, pas une
        provenance (sa confidence, elle, n'est délibérément pas affichée : c'est une
        ancre, pas un argument).

        Ne contient que ce qui change d'une ligne à l'autre : les règles, la
        nomenclature et le format de réponse sont dans les instructions, où ils
        restent en cache (cf. get_instructions).

        `extra_notices` ({code: notice}) ajoute la notice d'autres codes après celle du
        code jugé : c'est le second appel du mode `second_pass`, avec la notice de
        l'alternative trouvée au premier. Sans elle, le prompt est celui du mode `json`
        au caractère près.

        `guideline` ajoute, après les notices, les consignes SIRENE retrouvées pour le
        libellé (cf. GUIDELINE_FRAMINGS) ; `alternative_guideline`, celles retrouvées
        pour le code concurrent, au second appel du mode `second_pass`. Sans elles, le
        prompt est inchangé.
        """
        # La notice entière, exclusions comprises : c'est exactement là que se tranchent
        # les cas limites (« vente à domicile » n'est pas 47.91Z parce que la notice de
        # 47.91Z le dit), et la mettre ici évite au modèle de dépenser un tour d'outil
        # pour l'information dont il a besoin à tous les coups.
        notice = self.graph.get_notice(match_verification_input.code)
        if notice:
            code_definition_line = f"Notice officielle du code :\n{notice}"
        else:
            code_definition_line = (
                "Aucune notice trouvée dans la base pour ce code : appuie-toi sur "
                "ta connaissance de la nomenclature."
            )

        for other_code, other_notice in (extra_notices or {}).items():
            code_definition_line += f"\n\n        Notice officielle d'un code concurrent, {other_code} :\n{other_notice}"

        if guideline is not None:
            code_definition_line += (
                f"\n\n        {GUIDELINE_FRAMINGS[guideline.framing]}\n{guideline.text}"
            )
        if alternative_guideline is not None:
            code_definition_line += (
                "\n\n        Consignes de gestion SIRENE retrouvées pour le code concurrent "
                f"(mêmes réserves) :\n{alternative_guideline.text}"
            )

        explanation_line = ""
        if match_verification_input.proposed_explanation:
            explanation_line = (
                "\nExplication avancée pour ce code : "
                f"{match_verification_input.proposed_explanation}\n"
            )

        answer_line = (
            f"Rends ton verdict avec `{VERDICT_TOOL_NAME}`, en remplissant ses champs "
            "dans cet ordre :"
            if self.mode in TOOL_MODES
            else "Réponds dans cet ordre :"
        )

        prompt = f"""
        Audite ce couple ({NOMENCLATURE.item_lower}, code).

        {NOMENCLATURE.item_label} : {match_verification_input.activity}

        Code jugé : {match_verification_input.code}
        {code_definition_line}
        {explanation_line}
        {answer_line}
        1. `explanation` : {MAX_EXPLANATION_WORDS} mots maximum, opposant le code jugé
           et ton alternative sur un élément concret de notice.
        2. `match_score` : correspondance libellé / code jugé, en pourcentage.
        3. `alternative_code` : le code terminal, différent de {match_verification_input.code},
           qui correspondrait le mieux à {NOMENCLATURE.item_this} — toujours, même si le code jugé
           te paraît bon.
        4. `alternative_score` : correspondance libellé / alternative, en pourcentage.
        5. `is_match` : le code jugé tient-il ?
        6. `is_match_score` : netteté de ce verdict, en pourcentage.
        """
        return prompt

    async def __call__(self, match_verification_input: MatchVerificationInput):
        """Un verdict, selon le mode (cf. VerifierMode), avec les consignes SIRENE du
        libellé si un fournisseur est configuré."""
        guideline = await self._guideline(
            match_verification_input.activity, match_verification_input.code
        )
        if self.mode in TOOL_MODES:
            result = await self._call_tool_verdict(match_verification_input, guideline)
            return self._with_guidelines(result, guideline)

        result = self._with_guidelines(
            await super().__call__(match_verification_input, guideline=guideline), guideline
        )
        if self.mode != "second_pass":
            return result

        result.second_pass = False
        alternative = result.alternative_code
        close = abs(result.match_score - result.alternative_score) < ALTERNATIVE_WINS_MARGIN
        if not close or _same_code(alternative, match_verification_input.code):
            return result
        notice = self.graph.get_notice(alternative)
        if not notice:
            # Alternative hors de la base (code inventé ou mal formé) : rien à lire.
            return result
        alternative_guideline = await self._guideline(
            match_verification_input.activity,
            alternative,
            exclude=set(guideline.fiche_ids) if guideline else set(),
            for_alternative=True,
        )
        second = await super().__call__(
            match_verification_input,
            extra_notices={alternative: notice},
            guideline=guideline,
            alternative_guideline=alternative_guideline,
        )
        second.second_pass = True
        return self._with_guidelines(second, guideline, alternative_guideline)

    async def _guideline(
        self,
        activity: str,
        code: str,
        exclude: set[str] = frozenset(),
        for_alternative: bool = False,
    ) -> "GuidelineContext | None":
        if self.guidelines is None:
            return None
        provider = self.guidelines
        if for_alternative and provider.config.rerank_bonus < ALTERNATIVE_GUIDELINE_BONUS:
            provider = provider.with_config(rerank_bonus=ALTERNATIVE_GUIDELINE_BONUS)
        # L'embedding du libellé peut demander un appel réseau : hors de la boucle.
        return await asyncio.to_thread(provider.lookup, activity, code, exclude)

    @staticmethod
    def _with_guidelines(result, *contexts):
        shown = [c for c in contexts if c is not None]
        if shown:
            result.guideline_fiches = [f for c in shown for f in c.fiche_ids]
            result.guideline_score = shown[0].score
        return result

    async def _call_tool_verdict(
        self,
        match_verification_input: MatchVerificationInput,
        guideline: "GuidelineContext | None" = None,
    ):
        prompt = self.build_prompt(match_verification_input, guideline=guideline)
        if self.skill_hints:
            from src.agents.closers.explore import skill_hint_line

            prompt += "\n\n" + skill_hint_line(self.skills, match_verification_input.code)
        sink: list = []
        token = _CAPTURED_LOGPROBS.set(sink)
        try:
            result = await Runner.run(self.agent, prompt, max_turns=self.get_max_turns())
        finally:
            _CAPTURED_LOGPROBS.reset(token)
        # StopAtTools rend la sortie de l'outil de verdict, c'est-à-dire ses arguments
        # bruts (cf. _verdict_tool) : validés ici, une erreur de schéma fait échouer la
        # ligne, qui est alors rejouée par l'appelant.
        assessment = MatchAssessment.model_validate_json(result.final_output)
        return MatchVerificationResult(
            **assessment.model_dump(),
            # Le verdict est dans la dernière réponse du modèle.
            p_match=p_match_from_token_logprobs(sink[-1]) if sink else None,
            # Appels de lecture seulement : l'appel de verdict est la réponse.
            tool_call_count=count_tool_calls(result) - 1,
            tools_used=_tools_used(result),
        )


def _tools_used(result) -> list[str]:
    """Les outils de lecture appelés, dans l'ordre ; un skill avec son nom."""
    used = []
    for item in result.new_items:
        if item.type != "tool_call_item":
            continue
        name = getattr(item.raw_item, "name", "?")
        if name == VERDICT_TOOL_NAME:
            continue
        if name == "charger_skill":
            try:
                name += ":" + json.loads(item.raw_item.arguments).get("nom", "?")
            except (ValueError, AttributeError):
                name += ":?"
        used.append(name)
    return used


def _same_code(a: str | None, b: str | None) -> bool:
    norm = lambda c: (c or "").replace(".", "").strip().upper()  # noqa: E731
    return norm(a) == norm(b)


def _verdict_tool() -> FunctionTool:
    """L'outil par lequel le modèle rend son verdict en mode `tool_verdict`.

    Ses paramètres sont exactement MatchAssessment : avec `tool_choice="required"`,
    le décodage guidé de vLLM garantit des arguments conformes, ce que faisait le
    `response_format` du mode `json`, sans fermer la porte aux autres outils. Il ne
    fait rien : il rend ses arguments tels quels, que StopAtTools remonte comme sortie
    finale. `strict_json_schema=False` parce que le schéma Pydantic (bornes, champs
    décrits) n'est pas au format strict d'OpenAI ; la validation se fait au retour.
    """

    async def submit(_ctx, arguments: str) -> str:
        return arguments

    return FunctionTool(
        name=VERDICT_TOOL_NAME,
        description="Rend ton verdict final sur le couple audité. Appelle-le une seule "
        "fois, quand tu as conclu : c'est ta réponse.",
        params_json_schema=MatchAssessment.model_json_schema(),
        on_invoke_tool=submit,
        strict_json_schema=False,
    )
