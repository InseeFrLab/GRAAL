import logging
import math
import os
import unicodedata
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph, Neo4jVector
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel

from agents import function_tool
from src.nomenclature import NOMENCLATURE

logger = logging.getLogger(__name__)
load_dotenv(override=True)


def _freeze_dict(d: Dict[str, Any]) -> Tuple[Tuple[str, Any], ...]:
    """Convert dict to immutable tuple for caching."""
    return tuple(d.items())


def _freeze_list_of_dicts(lst: List[Dict[str, Any]]) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
    """Convert list[dict] to immutable structure for caching."""
    return tuple(_freeze_dict(d) for d in lst)


def _unfreeze_dict(t: Tuple[Tuple[str, Any], ...]) -> Dict[str, Any]:
    return dict(t)


def _unfreeze_list_of_dicts(t: Tuple[Tuple[Tuple[str, Any], ...], ...]) -> List[Dict[str, Any]]:
    return [dict(d) for d in t]


def make_tools(graph):
    @function_tool
    def get_code_information(code: str) -> Dict[str, Any]:
        """
        Retourne les informations complètes d'un code NACE.

        Args:
            code: Code NACE (ex: "62.01", "J", "62")

        Returns:
            Dictionnaire avec code, level, name, description, includes, includes_also,
            excludes, implementation_rule, is_final, parent_code et children (code et
            nom de chaque enfant direct)
        """
        data = graph.get_code_information(code)
        return data if data else {"error": f"Code {code} not found"}

    @function_tool
    def get_children(code: str) -> List[Dict[str, Any]]:
        """
        Retourne les enfants directs d'un code (niveau N+1).

        Args:
            code: Code parent

        Returns:
            Liste des codes enfants avec code, level, name, description, includes, excludes
        """
        return graph.get_children(code)

    @function_tool
    def get_descendants(code: str, levels: int = 2) -> List[Dict[str, Any]]:
        """
        Retourne les descendants d'un code jusqu'à N niveaux de profondeur.

        Args:
            code: Code de départ
            levels: Nombre de niveaux à descendre (défaut: 2, recommandé: ≤3)

        Returns:
            Liste de tous les descendants jusqu'au niveau spécifié
        """
        return graph.get_descendants(code, levels)

    @function_tool
    def get_siblings(code: str) -> List[Dict[str, Any]]:
        """
        Retourne les codes au même niveau hiérarchique (même parent).

        Args:
            code: Code dont on cherche les siblings

        Returns:
            Liste des codes siblings (excluant le code d'origine)
        """
        return graph.get_siblings(code)

    @function_tool
    def get_parent(code: str) -> Optional[Dict[str, Any]]:
        """
        Retourne le parent direct d'un code (niveau N-1).

        Args:
            code: Code dont on cherche le parent

        Returns:
            Dictionnaire du parent ou None si pas de parent
        """
        return graph.get_parent(code)

    return [get_code_information, get_children, get_descendants, get_siblings, get_parent]


def make_notice_tools(graph):
    """Un seul outil, volontairement : lire la notice de codes candidats.

    Les cinq outils de `make_tools` sont ceux d'un agent qui *explore* la hiérarchie
    sans la connaître. Un agent à qui le résumé complet de la nomenclature a déjà été
    donné (cf. MatchVerifier) la connaît : ce qui lui manque n'est jamais la structure,
    c'est le contenu d'une notice — inclusions, exclusions, règle d'affectation — pour
    départager deux codes qu'il a déjà en tête. Lui tendre les cinq outils lui coûterait
    ~500 tokens de schémas et autant d'occasions de repartir en navigation, sur un
    jugement qui tient en un tour.

    L'outil est *batch* (une liste de codes, pas un code) pour la même raison : un
    modèle qui interroge ses candidats un par un paie un aller-retour LLM complet par
    candidat, là où la latence visée se compte en secondes. En demander plusieurs d'un
    coup ramène l'exploration à un seul tour supplémentaire, quel que soit le nombre de
    codes examinés.
    """

    def get_notices(codes: List[str]) -> Dict[str, str]:
        return {
            code: graph.get_notice(code) or f"Aucune notice : code {code} inconnu de la base."
            for code in codes
        }

    # La docstring est la description de l'outil envoyée au modèle : elle nomme la
    # nomenclature du profil courant (cf. src.nomenclature), d'où son assemblage ici
    # plutôt qu'en littéral, avant que function_tool ne la lise.
    get_notices.__doc__ = f"""
        Retourne la notice officielle (nom, inclusions, exclusions, règle d'affectation)
        de plusieurs codes {NOMENCLATURE.summary_name} d'un coup.

        Args:
            codes: Codes {NOMENCLATURE.summary_name} à consulter, pointés ou non (ex: {NOMENCLATURE.example_tool_codes}).
                   Demande-les tous dans un seul appel plutôt qu'un par appel.

        Returns:
            Dictionnaire {{code demandé: notice}}, avec un message explicite pour un code
            inconnu de la base
        """

    return [function_tool(get_notices)]


def make_search_tool(graph, limit: int = 12, context: int = 90):
    """Recherche plein texte dans les notices des codes terminaux.

    Les outils de `make_tools` partent d'un code : l'agent ne lit que les notices des
    branches où le résumé (qui ne donne que les intitulés) l'a déjà orienté. Quand le
    mot du libellé n'est cité que dans la notice d'un code dont l'intitulé ne l'évoque
    pas — « réflexologie » et « hypnothérapie » dans 86.96Y « médecine traditionnelle,
    complémentaire et alternative » —, l'agent ne l'ouvre jamais et conclut ailleurs
    (96.22Y, soins de beauté). Cet outil part du mot, pas du code. Batch, comme
    `get_notices` : plusieurs termes en un seul tour.

    `limit` (codes renvoyés) et `context` (caractères d'extrait de part et d'autre du
    mot) règlent la taille de la sortie.
    """

    def search_notices(terms: List[str]) -> Dict[str, Any]:
        return graph.search_notices(terms, limit=limit, context=context)

    search_notices.__doc__ = f"""
        Cherche des mots dans les notices de tous les codes terminaux {NOMENCLATURE.summary_name}
        (intitulé, règle d'affectation, « comprend », « comprend également », « ne comprend pas »).
        Sans accents ni majuscules à respecter. Donnez des racines courtes pour couvrir les
        variantes (ex: "réflexolog", "maréch", "conciergerie"), plusieurs termes en un seul appel.

        Args:
            terms: Mots ou racines à chercher (3 caractères au moins chacun).

        Returns:
            Les codes terminaux qui citent ces termes (au plus {limit}), classés par pertinence :
            d'abord ceux qui citent plusieurs termes, et les termes rares plutôt que les
            mots courants. Pour chacun : code, nom, score, et ses citations (terme, section
            "intitulé", "comprend" ou "ne comprend pas", extrait de notice autour du mot).
            Une citation en « ne comprend pas » renvoie vers un autre code, indiqué dans
            l'extrait. Un code trouvé est un candidat à comparer, pas une réponse.
        """
    return [function_tool(search_notices)]


class Neo4JConfig(BaseModel):
    url: str
    username: str
    password: str


class Graph:
    def __init__(self, neo4j_config: Neo4JConfig) -> None:
        self.graph = Neo4jGraph(
            url=neo4j_config.url,
            username=neo4j_config.username,
            password=neo4j_config.password,
            enhanced_schema=True,
        )

        self.emb_model = OpenAIEmbeddings(
            model=os.environ["EMBEDDING_MODEL"],
            openai_api_base=os.environ["URL_EMBEDDING_API"],
            openai_api_key=os.environ["OPENAI_API_KEY"],
            check_embedding_ctx_length=False,
        )

        self.db = Neo4jVector.from_existing_graph(
            graph=self.graph,
            embedding=self.emb_model,
            index_name="id",
            node_label="Chunk",
            text_node_properties=["text"],
            keyword_index_name="text",
            embedding_node_property="embedding",
            search_type="vector",
        )

    # ------------------------------------------------------------------
    # Get tools
    # ------------------------------------------------------------------

    def get_tools(self):
        """
        Retourne les tools de navigation spécifiques au Navigator.

        Returns:
            Tuple des tools de navigation avec état
        """
        return make_tools(self)

    def get_search_tools(self, limit: int = 12, context: int = 90):
        """La recherche plein texte dans les notices (cf. `make_search_tool`)."""
        return make_search_tool(self, limit=limit, context=context)

    def get_notice_tools(self):
        """Le seul outil des agents qui connaissent déjà la nomenclature (cf.
        `make_notice_tools`) : la lecture batch de notices."""
        return make_notice_tools(self)

    def _with_dotted_retry(self, code: str, fetch):
        """Call `fetch(code)`, retrying once on a dotted variant if it comes back empty.

        Les noeuds du graphe utilisent un code pointé (ex: "85.51Y"), alors que les
        jeux de données bruts type NAF et l'API codif-ape en donnent la forme non
        pointée (ex: "8551Y"). Si le code tel quel ne matche aucun noeud, on retente
        avec un point inséré après les 2 premiers caractères. Partagé par tous les
        lookups par code (get_code_information, get_children, get_descendants,
        get_siblings, get_parent) plutôt que dupliqué dans chacun.

        En dernier recours, un code de classe qui n'existe pas comme noeud est résolu
        vers son unique sous-classe (cf. `resolve_code`).
        """
        data = fetch(code)
        if not data and "." not in code and len(code) > 2:
            code = f"{code[:2]}.{code[2:]}"
            data = fetch(code)
        if not data:
            resolved = self.resolve_code(code)
            if resolved != code:
                data = fetch(resolved)
        return data

    def resolve_code(self, code: str) -> str:
        """Le code tel qu'il existe dans le graphe : `code` s'il y est, sinon son unique
        variante à un caractère de plus, sinon `code` inchangé.

        En NAF 2025, une classe qui n'a qu'une seule sous-classe n'existe que sous la
        forme de cette sous-classe (« 70.20Y », pas de noeud « 70.20 ») — mais c'est le
        code NACE européen « 70.20 » que les modèles écrivent spontanément. Sans cette
        résolution, l'outil répondait « not found » et un code final « 70.20 » était
        compté faux alors que la réponse était juste.
        """
        if not code or self._cached_get_code_information(code):
            return code
        candidates = self._cached_single_char_extensions(code)
        return candidates[0] if len(candidates) == 1 else code

    def get_code_information(self, code: str) -> Dict[str, Any]:
        """Retourne les informations d'un code (nom, notice complète, parent, enfants).

        `description` est la notice telle qu'indexée (nom + section « comprend ») ;
        `includes`, `includes_also`, `excludes` et `implementation_rule` en donnent les
        sections séparément, `excludes` (« ne comprend pas ») n'étant présente que là.
        Certaines sections sont déjà incluses dans `description` selon le niveau du
        code : `get_notice` les recompose en dédupliquant.
        """
        data = self._with_dotted_retry(code, self._cached_get_code_information)
        return _unfreeze_dict(data) if data else {}

    def get_notice(self, code: str) -> str:
        """Notice officielle complète d'un code, prête à être mise dans un prompt.

        Recompose les sections renvoyées par `get_code_information` en dédupliquant :
        `description` (le champ indexé du noeud) contient déjà, selon le niveau du
        code, tout ou partie des autres sections, qu'il serait inutile de faire relire
        deux fois au modèle. Chaîne vide si le code est inconnu de la base.

        C'est ce que les agents « fermeurs » (cf. src.agents.closers) mettent dans leur
        prompt à la place des outils de navigation : la notice est la seule information
        dont ils ont besoin, et un lookup Neo4j la donne en entier, sans tour de dialogue
        ni risque que le modèle ne pense pas à la demander.
        """
        code_info = self.get_code_information(code)
        sections: List[str] = []
        for key in ("description", "implementation_rule", "includes", "includes_also", "excludes"):
            section = (code_info.get(key) or "").strip()
            if section and not any(section in seen for seen in sections):
                sections.append(section)
        return "\n\n".join(sections)

    # Sections cherchées par `search_notices`, dans l'ordre de priorité des résultats.
    _SEARCH_SECTIONS = (
        ("NAME", "intitulé"),
        ("Implementation_rule", "comprend"),
        ("Includes", "comprend"),
        ("IncludesAlso", "comprend"),
        ("Excludes", "ne comprend pas"),
    )

    @lru_cache(maxsize=1)
    def _final_notices(self) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
        query = """
        MATCH (n) WHERE n.FINAL = 1
        RETURN n.CODE AS CODE, n.NAME AS NAME, n.Implementation_rule AS Implementation_rule,
               n.Includes AS Includes, n.IncludesAlso AS IncludesAlso, n.Excludes AS Excludes
        ORDER BY n.CODE
        """
        return _freeze_list_of_dicts(self.graph.query(query))

    @staticmethod
    def _fold(text: str) -> str:
        """Minuscules sans accents, caractère pour caractère : les positions trouvées
        dans le texte replié valent dans le texte d'origine (pour l'extrait)."""
        out = []
        for ch in text:
            base = unicodedata.normalize("NFD", ch)[0].lower()
            out.append({"’": "'", "œ": "o"}.get(base, base))
        return "".join(out)

    # Poids d'une citation selon la section : l'intitulé décrit le code, « comprend »
    # le délimite, « ne comprend pas » renvoie ailleurs (l'extrait dit où).
    _SECTION_WEIGHT = {"intitulé": 3.0, "comprend": 2.0, "ne comprend pas": 0.5}

    def _find_term(self, needle: str, context: int = 90) -> Dict[str, Tuple[float, Dict[str, str]]]:
        """{code: (poids, citation)} des codes terminaux dont la notice cite `needle`
        (déjà replié), sur la section la plus forte. Un mot cité en début de mot pèse
        plus qu'une sous-chaîne (« pension » dans « suspension »)."""
        found = {}
        for node in map(_unfreeze_dict, self._final_notices()):
            for key, label in self._SEARCH_SECTIONS:
                text = node.get(key) or ""
                pos = self._fold(text).find(needle)
                if pos < 0:
                    continue
                word_start = pos == 0 or not text[pos - 1].isalnum()
                weight = self._SECTION_WEIGHT[label] * (1.0 if word_start else 0.6)
                start, end = max(0, pos - context), min(len(text), pos + len(needle) + context)
                extract = " ".join(text[start:end].split())
                found[node["CODE"]] = (
                    weight,
                    {
                        "name": node.get("NAME"),
                        "section": label,
                        "extract": ("…" if start else "")
                        + extract
                        + ("…" if end < len(text) else ""),
                    },
                )
                break
        return found

    def search_notices(
        self, terms: List[str], limit: int = 12, context: int = 90
    ) -> Dict[str, Any]:
        """Codes terminaux dont la notice cite les termes, classés par pertinence.

        Score d'un code : somme, sur les termes qu'il cite, du poids de la citation
        (section, début de mot) multiplié par la rareté du terme (idf) — un terme cité
        par 2 notices départage, un terme cité par 80 (« nettoyage », « vente ») presque
        pas. Un code qui cite plusieurs termes passe donc devant un code qui n'en cite
        qu'un. Le classement précédent (section puis ordre des codes) faisait remonter
        81.10Y devant 81.21Y sur « nettoyage », et les fonds de pension devant 01.62Y
        sur « pension »."""
        n_codes = len(self._final_notices())
        scores: Dict[str, float] = {}
        matches: Dict[str, List[Dict[str, str]]] = {}
        names: Dict[str, str] = {}
        too_short, no_hit = [], []
        for term in dict.fromkeys(t.strip() for t in terms or [] if t and t.strip()):
            needle = self._fold(term)
            if len(needle) < 3:
                too_short.append(term)
                continue
            found = self._find_term(needle, context)
            if not found:
                no_hit.append(term)
                continue
            idf = math.log((n_codes + 1) / (len(found) + 0.5))
            for code, (weight, citation) in found.items():
                scores[code] = scores.get(code, 0.0) + weight * idf
                names[code] = citation.pop("name")
                matches.setdefault(code, []).append({"terme": term, **citation})
        ranked = sorted(scores, key=lambda c: (-scores[c], c))[:limit]
        out: Dict[str, Any] = {
            "codes": [
                {"code": c, "name": names[c], "score": round(scores[c], 1), "citations": matches[c]}
                for c in ranked
            ]
        }
        if no_hit:
            out["sans_resultat"] = no_hit
        if too_short:
            out["trop_courts"] = too_short
        return out

    def get_children(self, code: str) -> List[Dict[str, Any]]:
        """Retourne les enfants directs d'un code (niveau N+1)."""
        data = self._with_dotted_retry(code, self._cached_get_children)
        return _unfreeze_list_of_dicts(data) if data else []

    def get_descendants(self, code: str, levels: int = 2) -> List[Dict[str, Any]]:
        """Retourne les descendants d'un code jusqu'à N niveaux de profondeur."""
        data = self._with_dotted_retry(code, lambda c: self._cached_get_descendants(c, levels))
        return _unfreeze_list_of_dicts(data) if data else []

    def get_siblings(self, code: str) -> List[Dict[str, Any]]:
        """Retourne les codes au même niveau hiérarchique (même parent)."""
        data = self._with_dotted_retry(code, self._cached_get_siblings)
        return _unfreeze_list_of_dicts(data) if data else []

    def get_parent(self, code: str) -> Optional[Dict[str, Any]]:
        """Retourne le parent direct d'un code (niveau N-1), ou None si pas de parent."""
        data = self._with_dotted_retry(code, self._cached_get_parent)
        return _unfreeze_dict(data) if data else None

    def first_leaf_from(self, code: str) -> str:
        """Deterministic, non-LLM walk down to a real leaf (first child at each level).

        Used as a last-resort fallback target when a classifier's own answer isn't a
        terminal position: this can't time out or hallucinate, at the cost of the
        resulting leaf being an arbitrary descendant rather than a considered choice.
        """
        seen = set()
        while code not in seen:
            seen.add(code)
            info = self.get_code_information(code)
            # Le code tel qu'il existe dans le graphe (pointé, ou résolu vers son unique
            # sous-classe, cf. _with_dotted_retry) plutôt que la forme reçue.
            code = info.get("code") or code
            if info.get("is_final"):
                return code
            children = self.get_children(code)
            if not children:
                return code
            code = children[0]["code"]
        return code

    def nearest_existing_code(self, code: str) -> Optional[str]:
        """Le code tel qu'il existe dans le graphe, ou à défaut son plus proche ancêtre
        existant, obtenu en tronquant le code caractère par caractère (« 47.91H », absent
        de la NAF 2025, donne « 47.91 » ; « 70.22Z », code NAF 2008, donne « 70.22 »).
        None si aucun préfixe n'existe.
        """
        while code:
            found = self.get_code_information(code).get("code")
            if found:
                return found
            code = code[:-1].rstrip(".")
        return None

    def get_leaves(self, code: str) -> List[Dict[str, Any]]:
        """Les codes terminaux sous `code` (lui-même s'il est terminal) : `{code, name}`,
        triés par code. Sert à faire choisir le modèle parmi de vrais codes terminaux
        quand il a conclu sur une position intermédiaire.
        """
        code = self.nearest_existing_code(code)
        if code is None:
            return []
        query = """
        MATCH (node {CODE: $code})-[:HAS_CHILD*0..]->(leaf)
        WHERE NOT (leaf)-[:HAS_CHILD]->()
        RETURN leaf.CODE as code, leaf.NAME as name
        ORDER BY leaf.CODE
        """
        return self.graph.query(query, params={"code": code})

    async def get_closest_codes(self, activity: str, top_k: int = 5) -> List[str]:
        retrieval = await self.db.asimilarity_search(
            f"query : {activity}", k=top_k, filter={"FINAL": 1}
        )
        return [item.metadata["CODE"] for item in retrieval]

    def get_summary_tree(self, max_level: int) -> List[Dict[str, Any]]:
        """Retourne tous les codes de niveau 1 à `max_level` (racine exclue), triés par
        niveau puis code, avec leur parent direct (`build_summary_text` les remet en
        ordre d'arbre à partir de `parent_code`).

        Sert de matière première à `build_nace_summary.py`, appelé une seule fois à la
        construction du résumé (pas un lookup à la volée) : pas de mise en cache, à la
        différence des autres méthodes de cette classe.
        """
        query = """
        MATCH (node)
        WHERE node.LEVEL > 0 AND node.LEVEL <= $max_level
        OPTIONAL MATCH (node)<-[:HAS_CHILD]-(parent)
        RETURN node.CODE as code,
               node.LEVEL as level,
               node.NAME as name,
               parent.CODE as parent_code
        ORDER BY node.LEVEL, node.CODE
        """
        return self.graph.query(query, params={"max_level": max_level})

    # ------------------------------------------------------------------
    # Cache management
    # ------------------------------------------------------------------

    def clear_caches(self) -> None:
        """Clear all internal caches (call on data reload)."""
        self._cached_get_code_information.cache_clear()
        self._cached_get_children.cache_clear()
        self._cached_get_descendants.cache_clear()
        self._cached_get_siblings.cache_clear()
        self._cached_get_parent.cache_clear()
        self._cached_search_codes.cache_clear()
        self._final_notices.cache_clear()
        self._cached_single_char_extensions.cache_clear()

    # ------------------------------------------------------------------
    # get_code_information
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_get_code_information(self, code: str) -> Tuple[Tuple[str, Any], ...]:
        # `text` is only the first half of a notice (the node's name plus its "comprend"
        # section), so a caller given `description` alone sees what the code covers and
        # never what it explicitly sends elsewhere. The exclusions are precisely what
        # settles a borderline case ("vente à domicile" is not 47.91Z because 47.91Z's
        # own notice says so), so they're selected here alongside the two other sections
        # the notice carries - which is also what this method's tool wrapper
        # (`get_code_information` in make_tools) has always advertised.
        query = """
        MATCH (node {CODE: $code})
        OPTIONAL MATCH (node)<-[:HAS_CHILD]-(parent)
        OPTIONAL MATCH (node)-[:HAS_CHILD]->(child)
        WITH node, parent,
            [c IN collect(child) WHERE c IS NOT NULL | {code: c.CODE, name: c.NAME}] as children
        RETURN node.CODE as code,
            node.LEVEL as level,
            node.NAME as name,
            node.FINAL as is_final,
            node.text as description,
            node.Includes as includes,
            node.IncludesAlso as includes_also,
            node.Excludes as excludes,
            node.Implementation_rule as implementation_rule,
            parent.CODE as parent_code,
            children
        """
        result = self.graph.query(query, params={"code": code})

        if not result:
            logger.info("No result in _cached_get_code_information")
            return ()
        # Une section absente du parquet de notices arrive en NaN (float), pas en None,
        # selon la façon dont le graphe a été construit : c'est le cas de
        # `Implementation_rule` sur presque toute la COICOP. On la ramène à None ici, une
        # fois, plutôt que de faire porter le test à chaque lecteur (`get_notice` faisait
        # `.strip()` dessus).
        result = _freeze_dict(
            {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in result[0].items()}
        )
        logger.info(f"_cached_get_code_information with code {code}: Return: {result}")
        return result

    # ------------------------------------------------------------------
    # get_children
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_single_char_extensions(self, code: str) -> Tuple[str, ...]:
        query = """
        MATCH (node)
        WHERE node.CODE STARTS WITH $code AND size(node.CODE) = size($code) + 1
        RETURN node.CODE as code
        """
        return tuple(r["code"] for r in self.graph.query(query, params={"code": code}))

    @lru_cache(maxsize=0)
    def _cached_get_children(self, code: str) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
        query = """
        MATCH (node {CODE: $code})-[:HAS_CHILD]->(child)
        RETURN child.CODE as code,
               child.LEVEL as level,
               child.FINAL as is_final,
               child.NAME as name,
               child.text as description,
               child.Includes as includes,
               child.Excludes as excludes
        ORDER BY code
        """
        result = self.graph.query(query, params={"code": code})
        return _freeze_list_of_dicts(result)

    # ------------------------------------------------------------------
    # get_descendants
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_get_descendants(
        self, code: str, levels: int
    ) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
        query = f"""
        MATCH (node {{CODE: $code}})-[:HAS_CHILD*{levels}]->(descendant)
        RETURN descendant.CODE as code,
               descendant.LEVEL as level,
               descendant.FINAL as is_final,
               descendant.NAME as name,
               descendant.text as description,
               descendant.Includes as includes,
               descendant.Excludes as excludes
        ORDER BY descendant.CODE
        """
        result = self.graph.query(query, params={"code": code})
        return _freeze_list_of_dicts(result)

    # ------------------------------------------------------------------
    # get_siblings
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_get_siblings(self, code: str) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
        query = """
        MATCH (node {CODE: $code})<-[:HAS_CHILD]-(parent)
        MATCH (parent)-[:HAS_CHILD]->(sibling)
        WHERE sibling.CODE <> $code
        RETURN sibling.CODE as code,
               sibling.LEVEL as level,
               sibling.NAME as name,
               sibling.FINAL as is_final,
               sibling.text as description,
               sibling.Includes as includes,
               sibling.Excludes as excludes
        ORDER BY sibling.CODE
        """
        result = self.graph.query(query, params={"code": code})
        return _freeze_list_of_dicts(result)

    # ------------------------------------------------------------------
    # get_parent
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_get_parent(self, code: str) -> Tuple[Tuple[str, Any], ...]:
        query = """
        MATCH (node {CODE: $code})<-[:HAS_CHILD]-(parent)
        RETURN parent.CODE as code,
               parent.LEVEL as level,
               parent.NAME as name,
               parent.text as description
        """
        result = self.graph.query(query, params={"code": code})
        if not result:
            logger.info("No result for _cached_get_parent")
            return ()
        return _freeze_dict(result[0])

    # ------------------------------------------------------------------
    # search_codes
    # ------------------------------------------------------------------

    @lru_cache(maxsize=0)
    def _cached_search_codes(self, search_term: str) -> Tuple[Tuple[Tuple[str, Any], ...], ...]:
        query = """
        MATCH (node)
        WHERE toLower(node.NAME) CONTAINS toLower($search_term)
           OR toLower(node.text) CONTAINS toLower($search_term)
        RETURN node.CODE as code,
               node.LEVEL as level,
               node.FINAL as is_final,
               node.NAME as name,
               node.text as description
        ORDER BY node.LEVEL, node.CODE
        LIMIT 20
        """
        result = self.graph.query(query, params={"search_term": search_term})
        return _freeze_list_of_dicts(result)
