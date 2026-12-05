"""Outils et skills du mode `explore` du MatchVerifier : naviguer dans les notices.

Le mode `tool_verdict` ne donne au modèle qu'un outil (`get_notices`) et une seule ronde
de lecture. Ici, il a de quoi chercher où la nomenclature parle d'une activité, comparer
des codes voisins, consulter les consignes SIRENE et charger une méthode de codage,
sur plusieurs tours, avant de rendre son verdict par l'outil de verdict.

Outils (tous en lecture, sans effet de bord) :

- `chercher_notices(requete)` : où la nomenclature parle de cette activité. Deux
  recherches mises bout à bout : par mots (chaque ligne de notice qui contient tous les
  mots de la requête, exclusions comprises, avec leur renvoi « cf. ») et par sens
  (index vectoriel des notices). Les exclusions sont l'endroit où se tranchent les cas
  limites, d'où la recherche par mots : une exclusion qui renvoie ailleurs n'a pas
  forcément le sens global de la notice qui la porte ;
- `get_notices(codes)` : la notice complète de plusieurs codes (cf. Graph) ;
- `codes_voisins(code)` : la classe parente et les sous-classes sœurs, avec leur nom ;
- `chercher_consignes(requete)` : les passages des fiches SIRENE les plus proches ;
- `charger_skill(nom)` : une méthode de codage écrite pour un type de cas (activité
  principale, immobilier, santé…). Seuls le nom et la description de chaque skill
  sont dans les instructions ; le corps n'est lu qu'à la demande.

Les skills sont des fichiers Markdown à en-tête YAML (cf. SkillLibrary), écrits à
partir des fiches SIRENE. Comme les fiches, ils sont internes : ils ne sont pas dans
le dépôt, mais dans `data/guidelines/<nomenclature>/skills/` (ignoré par git) et, pour
référence, sur S3 (SKILLS_S3_DIR).
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agents import function_tool

from src.nomenclature import NOMENCLATURE

if TYPE_CHECKING:
    from src.guidelines.index import GuidelineIndex
    from src.neo4j_graph.graph import Graph

logger = logging.getLogger(__name__)

DEFAULT_SKILLS_DIR = os.path.join("data", "guidelines", NOMENCLATURE.key, "skills")
# Copie de référence des brouillons (internes, comme les fiches) : à passer en
# `--skills` pour ne pas dépendre d'une copie locale.
SKILLS_S3_DIR = f"s3://projet-ape/guidelines/skills/{NOMENCLATURE.key}"

# Bornes des réponses d'outil : chaque token lu est relu à chaque tour suivant.
KEYWORD_HITS = 12
VECTOR_HITS = 6
FICHE_HITS = 3
FICHE_PASSAGE_WORDS = 220
SNIPPET_CHARS = 240


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


@dataclass
class Skill:
    name: str
    description: str
    body: str
    codes: list[str]
    sources: list[str]


def _parse_list(value: str) -> list[str]:
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return [v.strip().strip("'\"") for v in value.split(",") if v.strip()]


def parse_skill(text: str) -> Skill:
    """Un skill : en-tête `---` (name, description, codes, sources) puis le corps."""
    match = re.match(r"\s*---\n(.*?)\n---\n(.*)", text, re.S)
    if not match:
        raise ValueError("skill sans en-tête ---")
    header: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            header[key.strip()] = value.strip()
    if not header.get("name") or not header.get("description"):
        raise ValueError("skill sans name ou description")
    return Skill(
        name=header["name"],
        description=header["description"],
        body=match.group(2).strip(),
        codes=_parse_list(header.get("codes", "")),
        sources=_parse_list(header.get("sources", "")),
    )


class SkillLibrary:
    """Les skills d'un dossier, chargés une fois."""

    def __init__(self, skills: list[Skill]):
        self.skills = {s.name: s for s in sorted(skills, key=lambda s: s.name)}

    @classmethod
    def load(cls, directory: str = DEFAULT_SKILLS_DIR) -> "SkillLibrary":
        """Les skills d'un dossier local ou S3 (`s3://...`, cf. SKILLS_S3_DIR)."""
        from src.utils import storage

        skills = []
        for name in storage.list_dir(directory):
            if name.endswith(".md"):
                path = directory.rstrip("/") + "/" + name
                with storage.open_path(path, "r", encoding="utf-8") as f:
                    skills.append(parse_skill(f.read()))
        if not skills:
            raise ValueError(f"aucun skill dans {directory}")
        return cls(skills)

    def index_text(self) -> str:
        return "\n".join(f"        - `{s.name}` : {s.description}" for s in self.skills.values())

    def covering(self, code: str) -> list[str]:
        """Les skills dont la liste de codes contient `code` (avec ou sans point)."""
        key = code.replace(".", "").upper()
        return [
            s.name
            for s in self.skills.values()
            if key in {c.replace(".", "").upper() for c in s.codes}
        ]

    def read(self, name: str) -> str:
        skill = self.skills.get(name.strip().strip("`"))
        if skill is None:
            return f"Skill inconnu : {name!r}. Skills disponibles : {', '.join(self.skills)}."
        return skill.body


# ---------------------------------------------------------------------------
# Recherche dans les notices
# ---------------------------------------------------------------------------


def _fold(text: str) -> str:
    """Minuscules sans accents, pour une recherche par mots tolérante."""
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


_STOPWORDS = {
    "de", "des", "du", "la", "le", "les", "un", "une", "et", "en", "a", "au", "aux",
    "pour", "par", "sur", "dans", "d", "l", "ou", "avec", "sans",
}  # fmt: skip


def _query_words(query: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", _fold(query))
    return [w for w in words if w not in _STOPWORDS and len(w) > 1]


def _stem_match(word: str, line_words: set[str]) -> bool:
    """Un mot de la requête est dans la ligne, au pluriel ou à la flexion près
    (préfixe commun de 5 lettres au moins, ou mot exact s'il est court)."""
    if word in line_words:
        return True
    if len(word) < 5:
        return False
    stem = word[: max(5, len(word) - 2)]
    return any(w.startswith(stem) for w in line_words)


@dataclass
class NoticeLine:
    code: str
    name: str
    section: str  # "comprend" | "comprend aussi" | "ne comprend pas"
    text: str
    words: set[str]


class NoticeSearch:
    """Les lignes de toutes les notices de codes terminaux, pour la recherche par mots,
    et l'index vectoriel du graphe pour la recherche par sens."""

    def __init__(self, graph: "Graph", lines: list[NoticeLine], names: dict[str, str]):
        self.graph = graph
        self.lines = lines
        self.names = names

    @classmethod
    def from_graph(cls, graph: "Graph") -> "NoticeSearch":
        rows = graph.graph.query(
            "MATCH (c:Chunk) WHERE c.FINAL = 1 RETURN c.CODE AS code, c.NAME AS name, "
            "c.Includes AS inc, c.IncludesAlso AS inc2, c.Excludes AS exc"
        )
        return cls(graph, *cls.index_rows(rows))

    @staticmethod
    def index_rows(rows: list[dict[str, Any]]) -> tuple[list[NoticeLine], dict[str, str]]:
        lines: list[NoticeLine] = []
        names: dict[str, str] = {}
        for row in rows:
            names[row["code"]] = row["name"]
            for key, section in (
                ("inc", "comprend"),
                ("inc2", "comprend aussi"),
                ("exc", "ne comprend pas"),
            ):
                value = row.get(key)
                if not isinstance(value, str):
                    continue
                for raw in value.split("\n"):
                    text = raw.strip(" -•\t")
                    if len(text) < 4 or text.lower().startswith("cette sous-classe"):
                        continue
                    words = set(re.findall(r"[a-z0-9]+", _fold(text)))
                    lines.append(NoticeLine(row["code"], row["name"], section, text, words))
        return lines, names

    def keyword(self, query: str, k: int = KEYWORD_HITS) -> list[dict[str, str]]:
        words = _query_words(query)
        if not words:
            return []
        scored = []
        for line in self.lines:
            hits = sum(_stem_match(w, line.words) for w in words)
            # Tous les mots, ou tous sauf un pour une requête de trois mots et plus.
            if hits == len(words) or (len(words) >= 3 and hits == len(words) - 1):
                scored.append((hits, len(line.text), line))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [
            {
                "code": line.code,
                "nom": line.name,
                "rubrique": line.section,
                "ligne": line.text[:SNIPPET_CHARS],
            }
            for _, _, line in scored[:k]
        ]

    async def semantic(self, query: str, k: int = VECTOR_HITS) -> list[dict[str, str]]:
        docs = await self.graph.db.asimilarity_search(f"query : {query}", k=k, filter={"FINAL": 1})
        return [{"code": d.metadata["CODE"], "nom": d.metadata.get("NAME", "")} for d in docs]


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------


def make_explore_tools(
    graph: "Graph",
    notice_search: NoticeSearch,
    fiche_index: "GuidelineIndex | None" = None,
    skills: SkillLibrary | None = None,
) -> list:
    """Les outils de navigation du mode `explore` (sans l'outil de verdict)."""

    @function_tool
    async def chercher_notices(requete: str) -> dict[str, Any]:
        """Cherche où la nomenclature parle d'une activité : dans quelles notices, et dans
        quelle rubrique (comprend, comprend aussi, ne comprend pas). Une ligne « ne
        comprend pas » renvoie souvent au bon code (« cf. ... »).

        Args:
            requete: Quelques mots-clés de l'activité (ex: "location bureaux meublés"),
                pas une phrase. Plusieurs recherches courtes valent mieux qu'une longue.

        Returns:
            `lignes` : lignes de notices qui contiennent ces mots ; `proches` : codes dont
            la notice est la plus proche par le sens.
        """
        lines = notice_search.keyword(requete)
        try:
            near = await notice_search.semantic(requete)
        except Exception as exc:  # l'index vectoriel est un plus, pas une condition
            logger.warning(f"recherche vectorielle des notices indisponible : {exc}")
            near = []
        return {"lignes": lines, "proches": near}

    @function_tool
    def codes_voisins(code: str) -> dict[str, Any]:
        """Les codes voisins d'un code : sa classe parente et ses sous-classes sœurs
        (code et nom), pour vérifier qu'aucun voisin ne convient mieux.

        Args:
            code: Un code terminal, pointé (ex: "68.20A").

        Returns:
            `parent` et `soeurs` (code, nom).
        """
        parent = graph.get_parent(code) or {}
        siblings = graph.get_siblings(code) or []
        return {
            "parent": {"code": parent.get("code"), "nom": parent.get("name")},
            "soeurs": [{"code": s["code"], "nom": s["name"]} for s in siblings],
        }

    tools = [chercher_notices, *graph.get_notice_tools(), codes_voisins]

    if fiche_index is not None:

        @function_tool
        async def chercher_consignes(requete: str) -> list[dict[str, str]]:
            """Cherche dans les consignes de gestion SIRENE (fiches internes) : conventions
            de codage, codes par défaut et cas particuliers que les notices ne tranchent
            pas. Elles font foi sur la notice quand elles traitent l'activité.

            Args:
                requete: L'activité, en quelques mots (ex: "psychologue thérapeute").

            Returns:
                Les passages les plus proches, avec le titre de leur fiche et leur
                similarité (sous 0,6, la fiche parle souvent d'autre chose).
            """
            from src.guidelines.index import _truncate

            vector = (await asyncio.to_thread(fiche_index.embed_queries, [requete]))[0]
            hits = fiche_index.retrieve(vector, unit="passage", k=FICHE_HITS)
            out = []
            for hit in hits:
                passages = fiche_index._passages_by_fiche.get(hit.fiche_id, [])
                text = passages[hit.position or 0] if passages else ""
                out.append(
                    {
                        "fiche": hit.title,
                        "similarite": f"{hit.score:.2f}",
                        "passage": _truncate(text, FICHE_PASSAGE_WORDS),
                    }
                )
            return out

        tools.append(chercher_consignes)

    if skills is not None:

        @function_tool
        def charger_skill(nom: str) -> str:
            """Charge une méthode de codage écrite pour un type de cas (liste des skills
            dans tes instructions). Charge-la dès que le libellé relève de son domaine,
            avant de conclure, et applique-la.

            Args:
                nom: Le nom exact du skill (ex: "activite-principale").

            Returns:
                Le texte du skill.
            """
            return skills.read(nom)

        tools.append(charger_skill)

    return tools


def skill_hint_line(skills: SkillLibrary, code: str) -> str:
    """Ligne ajoutée au message (mode `explore` avec `skill_hints`) : les skills qui
    citent le code jugé, pour que le modèle n'ait pas à les repérer dans l'index."""
    names = skills.covering(code)
    if not names:
        return "Skills qui citent ce code : aucun."
    return "Skills qui citent ce code : " + ", ".join(f"`{n}`" for n in names) + "."


def explore_instructions(
    max_turns: int,
    has_fiches: bool,
    skills: SkillLibrary | None,
    verdict_tool: str,
    skill_hints: bool = False,
) -> str:
    """Le paragraphe des instructions propre au mode `explore` (remplace celui qui
    rationne `get_notices`)."""
    tool_lines = [
        "        - `chercher_notices` : où la nomenclature parle de l'activité, exclusions "
        "comprises ;",
        "        - `get_notices` : la notice complète de plusieurs codes d'un coup ;",
        "        - `codes_voisins` : la classe parente et les sous-classes sœurs d'un code ;",
    ]
    if has_fiches:
        tool_lines.append(
            "        - `chercher_consignes` : les consignes de gestion SIRENE (conventions, "
            "codes par défaut) ; quand elles traitent l'activité, elles font foi ;"
        )
    if skills is not None:
        tool_lines.append("        - `charger_skill` : une méthode de codage pour un type de cas ;")
    text = f"""
        Ce résumé ne donne que le code et le nom. Pour juger, tu disposes d'outils de
        lecture, à utiliser librement selon le cas :
{chr(10).join(tool_lines)}
        - `{verdict_tool}` : ton verdict final, qui termine l'audit.

        Démarche : avant de conclure, vérifie au moins une piste concurrente dans les
        notices (une exclusion du code jugé, la notice de ton alternative, ou une
        recherche sur l'activité). Si un outil contredit ta première impression, c'est
        lui qui l'emporte. Ton explication cite ce qui a tranché : « notice 68.20B
        (ne comprend pas …) », « consigne <titre de fiche> », « skill <nom> ». Tu as
        au plus {max_turns - 1} tours d'outils avant le verdict : regroupe tes lectures
        (plusieurs appels d'outils dans le même tour, plusieurs codes par `get_notices`).
        La notice du code jugé t'est déjà donnée dans le message. Tu ne réponds que par
        des appels d'outil ; `{verdict_tool}`, ta réponse finale, s'appelle seul, dans un
        tour à part."""
    if skills is not None:
        text += f"""

        Skills disponibles (charge celui qui couvre le libellé avant de conclure) :
{skills.index_text()}"""
        if skill_hints:
            text += """

        Le message signale les skills qui citent le code jugé : c'est une piste, pas
        une obligation ; le libellé peut relever d'un autre skill, ou d'aucun."""
    return text
