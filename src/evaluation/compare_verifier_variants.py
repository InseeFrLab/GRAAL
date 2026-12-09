"""Comparer les modes de rendu du MatchVerifier sur un même échantillon NAF 2008.

Le MatchVerifier déclare un outil, `get_notices`, qu'il n'a jamais pu appeler : en
sortie structurée, le SDK envoie un `response_format` JSON à chaque tour et vLLM
contraint toute la réponse à ce schéma (cf. VerifierMode dans
src.agents.closers.match_verifier). Deux façons de lui rendre les notices sont
comparées ici au réglage historique, sur les mêmes paires :

- `json` : le réglage historique, rejoué (sert aussi à mesurer le bruit d'un run à
  l'autre, par comparaison avec le run de référence déjà calculé) ;
- `tool_verdict` : le verdict devient un outil, le modèle choisit de lire ou non ;
- `second_pass` : relance avec la notice de l'alternative quand le verdict est serré.

Échantillon : uniquement des libellés mis de côté par src.evaluation.conventions_naf2008
(`is_holdout`), qu'aucune étape de rédaction de conventions n'a vus, pour que la
même partie serve plus tard à mesurer les fiches de consignes et les conventions.
Tirage stratifié en trois strates de taille égale, définies sur le run de référence :

- `serre` : écart entre `match_score` et `alternative_score` sous 20 points, là où la
  notice de l'alternative devrait décider ;
- `erreur` : code de production faux (≠ code humain), verdict non serré ;
- `juste` : code de production juste, verdict non serré.

Chaque paire porte le poids de sa strate (taille de la strate dans la partie mise de
côté / taille tirée), d'où des métriques ramenées à la population, à côté des
chiffres par strate.

Les trois variantes tournent entrelacées, sous un même plafond de concurrence, pour
que les temps mesurés le soient sous la même charge de l'endpoint. Chaque ligne est
journalisée au fil de l'eau (un checkpoint par variante, repris avec --resume).

Variantes avec fiches de consignes (cf. src.guidelines, VARIANTS) : chacune change un
seul réglage par rapport à `passage_full` (index par passages, fiche montrée entière,
une fiche, pas de bonus de code, présentation « fait foi »), pour isoler l'effet de
l'unité de recherche, de ce qui est montré, du tri par code, du nombre de fiches et de
la présentation ; deux autres l'associent aux modes `second_pass` (fiche de
l'alternative en plus) et `tool_verdict`. Elles tournent au seuil de similarité
RUN_MIN_SCORE ; le rapport rejoue des seuils plus hauts sans nouvel appel (sous le
seuil, la paire garde le verdict `json` sans fiche).

Deux économies, qui ne changent aucun résultat :

- en mode `json`, deux variantes qui donnent **le même prompt** à une paire (pas de
  fiche au-dessus du seuil, fiche courte montrée pareil en entier et en extrait...)
  partagent un seul appel (`shared_from` dit de quelle variante vient le verdict) ;
- `--import-run` reprend l'échantillon et les checkpoints d'un run précédent pour les
  variantes déjà calculées (`json`, `tool_verdict`, `second_pass`), dont le prompt
  sans fiche n'a pas changé.

Les sorties contiennent des libellés, sauf report.md, agrégé : elles restent sous
data/eval/verifier_variants_naf2008/ (ignoré par git). review.parquet rassemble, pour
relecture, les paires dont une variante avec fiches change le verdict de `json`.

Usage :
    NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
        --n-samples 300 --concurrency 8
    NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants report \
        --run-dir data/eval/verifier_variants_naf2008/<commit>/<modèle>
    # grille des fiches, en reprenant le run des modes :
    NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
        --variants fiches --import-run data/eval/verifier_variants_naf2008/<run précédent>
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import random
import shutil
import time
from dataclasses import dataclass, replace

import polars as pl
from langfuse import propagate_attributes

from src.agents.closers.match_verifier import (
    ALTERNATIVE_WINS_MARGIN,
    VERIFIER_MODES,
    MatchVerificationInput,
    MatchVerifier,
)
from src.config import neo4j_config
from src.evaluation.conventions_naf2008 import DEFAULT_PAIRS, DEFAULT_RESULTS, is_holdout
from src.evaluation.match_verifier_eval import (
    PROMPT_FILES,
    prepare_expected_pairs,
)
from src.evaluation.metrics import is_within_branch
from src.evaluation.row_id import row_id_for
from src.guidelines.index import (
    DEFAULT_FICHES,
    GuidelineConfig,
    GuidelineIndex,
    GuidelineProvider,
    cites,
)
from src.neo4j_graph.graph import Graph
from src.utils.logging import configure_logging
from src.utils.retry import call_with_retries
from src.utils.run_provenance import assert_clean, run_subpath

configure_logging()
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT = "data/eval/verifier_variants_naf2008"
SAMPLE_FILENAME = "sample.parquet"
RESULTS_FILENAME = "results.parquet"
SUMMARY_FILENAME = "summary.json"
REPORT_FILENAME = "report.md"
STRATA = ("serre", "erreur", "juste")
POPULATIONS = ("holdout", "all")
PARTS = ("holdout", "decouverte")
# Bootstrap apparié des écarts entre deux variantes (cf. paired_bootstrap) : tirages,
# niveau de l'intervalle, comparaisons calculées quand les deux variantes sont là.
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_PAIRS = (
    ("cascade_rejet", "explore_skills"),
    ("cascade_rejet", "json"),
    ("explore_skills", "json"),
    ("cascade_serre", "explore_skills"),
)
# La référence : le run complet déjà calculé, mode `json`, sur un commit antérieur.
REFERENCE = "reference"

_MAX_ATTEMPTS = 2

KEY = ["libelle", "current_code", "expected_code"]
REVIEW_FILENAME = "review.parquet"
IMPORTED_FILENAME = "imported.json"

# Seuil de similarité auquel tournent les variantes avec fiches ; le rapport rejoue les
# seuils de SWEEP_THRESHOLDS au-dessus, sans nouvel appel.
RUN_MIN_SCORE = 0.60
SWEEP_THRESHOLDS = (0.60, 0.65, 0.70, 0.75)


@dataclass(frozen=True)
class VariantSpec:
    mode: str
    guideline: GuidelineConfig | None = None
    # > 0 : même prompt rejoué à dessein (mesure du bruit d'un run à l'autre) ; n'est
    # pas partagé avec la variante dont il reprend le prompt.
    replicate: int = 0
    # règle de décision dite au modèle (cf. MatchVerifier) ; None : celle par défaut
    margin: int | None = None
    incompatible_below: int | None = None
    # mode `explore` : consignes SIRENE à la demande (outil), skills de codage
    explore_fiches: bool = False
    explore_skills: bool = False
    # vérificateur en cascade : `json`, puis `explore_skills` selon ce déclencheur
    # (cf. src.agents.closers.cascade) ; `mode` vaut alors "cascade"
    cascade: str | None = None
    # second vérificateur de la cascade
    slow: str = "explore_skills"
    # jeu de skills : None, celui par défaut (ou --skills) ; sinon un suffixe de dossier
    # (« v2 » : data/guidelines/<nomenclature>/skills_v2), pour comparer deux jeux
    skills_set: str | None = None
    # mode `explore` : le message signale les skills qui citent le code jugé
    skill_hints: bool = False

    def verifier_kwargs(self) -> dict:
        out = {}
        if self.margin is not None:
            out["margin"] = self.margin
        if self.incompatible_below is not None:
            out["incompatible_below"] = self.incompatible_below
        return out


_PASSAGE_FULL = GuidelineConfig(unit="passage", content="full", min_score=RUN_MIN_SCORE)

# Chaque variante à fiches ne change qu'un réglage de `passage_full`.
VARIANTS: dict[str, VariantSpec] = {
    "json": VariantSpec("json"),
    # témoin de bruit : `json` rejoué, sur le même modèle et dans le même run
    "json_rep": VariantSpec("json", replicate=1),
    "tool_verdict": VariantSpec("tool_verdict"),
    "second_pass": VariantSpec("second_pass"),
    # unité de recherche : la fiche (titre + début) au lieu des passages
    "fiche_full": VariantSpec("json", replace(_PASSAGE_FULL, unit="fiche")),
    "passage_full": VariantSpec("json", _PASSAGE_FULL),
    # ce qu'on montre : le passage et son contexte au lieu de la fiche entière
    "passage_ctx": VariantSpec("json", replace(_PASSAGE_FULL, content="passage_ctx")),
    # tri : bonus aux passages qui citent le code jugé
    "passage_full_rerank": VariantSpec("json", replace(_PASSAGE_FULL, rerank_bonus=0.03)),
    # nombre : deux fiches distinctes
    "passage_full_k2": VariantSpec("json", replace(_PASSAGE_FULL, k=2)),
    # présentation : pour information, sans primauté sur la notice
    "passage_full_neutral": VariantSpec("json", replace(_PASSAGE_FULL, framing="neutral")),
    # les deux réglages favorables du premier run (index par fiche, présentation neutre)
    "fiche_full_neutral": VariantSpec(
        "json", replace(_PASSAGE_FULL, unit="fiche", framing="neutral")
    ),
    # témoin : même réglage, aux mêmes paires, une fiche tirée au hasard sans rapport
    "placebo_neutral": VariantSpec(
        "json", replace(_PASSAGE_FULL, unit="fiche", framing="neutral", placebo=True)
    ),
    # règle de décision sans bénéfice du doute : rejet si l'alternative dépasse le code
    # jugé de 10 points (au lieu de 20), ou fait au moins aussi bien
    "strict10": VariantSpec("json", margin=10),
    "strict0": VariantSpec("json", margin=0),
    "passage_full_strict10": VariantSpec("json", _PASSAGE_FULL, margin=10),
    # avec les modes qui lisent d'autres notices
    "second_pass+passage_full": VariantSpec("second_pass", _PASSAGE_FULL),
    "tool_verdict+passage_full": VariantSpec("tool_verdict", _PASSAGE_FULL),
    # navigation libre dans les notices (cf. src.agents.closers.explore), puis avec
    # les consignes à la demande, puis avec les skills de codage en plus
    "explore": VariantSpec("explore"),
    "explore_fiches": VariantSpec("explore", explore_fiches=True),
    "explore_skills": VariantSpec("explore", explore_fiches=True, explore_skills=True),
    # témoin de bruit du mode `explore` : `explore_skills` rejoué
    "explore_skills_rep": VariantSpec(
        "explore", explore_fiches=True, explore_skills=True, replicate=1
    ),
    # `json` partout, `explore_skills` quand `json` rejette (ou hésite) ; rejouable sans
    # appel depuis les checkpoints des deux (sous-commande `cascade`)
    "cascade_rejet": VariantSpec("cascade", cascade="rejet"),
    "cascade_serre": VariantSpec("cascade", cascade="serre"),
    # jeu de skills élargi (8 + 6 ciblés sur les reprises sans skill), à comparer au
    # jeu de 8 ; seul le dossier des skills change
    "explore_skills_v2": VariantSpec(
        "explore", explore_fiches=True, explore_skills=True, skills_set="v2"
    ),
    "cascade_rejet_v2": VariantSpec("cascade", cascade="rejet", slow="explore_skills_v2"),
    # les skills qui citent le code jugé signalés dans le message, plutôt que repérés
    # par le modèle dans l'index
    "explore_skills_v2_hint": VariantSpec(
        "explore", explore_fiches=True, explore_skills=True, skills_set="v2", skill_hints=True
    ),
    "cascade_rejet_v2_hint": VariantSpec("cascade", cascade="rejet", slow="explore_skills_v2_hint"),
}
GROUPS = {
    "modes": [*(m for m in VERIFIER_MODES if m != "explore"), "json_rep"],
    "fiches": ["json", *(name for name, spec in VARIANTS.items() if spec.guideline)],
    "regle": ["json", "json_rep", "strict10", "strict0", "passage_full", "passage_full_strict10"],
    "explore": ["json", "json_rep", "explore", "explore_fiches", "explore_skills"],
    "cascade": ["json", "json_rep", "explore_skills", "cascade_rejet", "cascade_serre"],
    "skills_v2": [
        "json",
        "json_rep",
        "explore_skills",
        "explore_skills_v2",
        "cascade_rejet",
        "cascade_rejet_v2",
    ],
    "bruit_explore": ["json", "json_rep", "explore_skills", "explore_skills_rep"],
    # toute la population : `run --variants json,explore_skills`, puis `cascade`, puis
    # `report --variants complet` (les cascades se rejouent sans appel)
    "complet": ["json", "explore_skills", "cascade_rejet", "cascade_serre"],
}


class VerifierFactory:
    """Construit le vérificateur de chaque variante ; l'index des fiches et les skills
    ne sont chargés qu'une fois, et seulement si une variante en a besoin."""

    def __init__(self, graph: Graph, fiches_path: str, skills_dir: str | None = None):
        self.graph = graph
        self.fiches_path = fiches_path
        self.skills_dir = skills_dir
        self._index = None
        self._skills = {}
        self._provider = None

    def index(self) -> GuidelineIndex:
        if self._index is None:
            self._index = GuidelineIndex.load(self.fiches_path)
        return self._index

    def skills(self, skills_set: str | None = None):
        if skills_set not in self._skills:
            from src.agents.closers.explore import DEFAULT_SKILLS_DIR, SkillLibrary

            if skills_set is None:
                directory = self.skills_dir or DEFAULT_SKILLS_DIR
            else:
                directory = f"{DEFAULT_SKILLS_DIR}_{skills_set}"
            self._skills[skills_set] = SkillLibrary.load(directory)
        return self._skills[skills_set]

    def provider(self, libelles: list[str]) -> GuidelineProvider:
        if self._provider is None:
            self._provider = GuidelineProvider(self.index(), GuidelineConfig())
            self._provider.prefetch(libelles)
        return self._provider

    def build(self, variant: str, libelles: list[str]) -> MatchVerifier:
        spec = VARIANTS[variant]
        if spec.cascade is not None:
            from src.agents.closers.cascade import CascadeVerifier

            verifier = CascadeVerifier(
                self.build("json", libelles), self.build(spec.slow, libelles), spec.cascade
            )
            verifier.replicate = spec.replicate
            return verifier
        kwargs = spec.verifier_kwargs()
        if spec.guideline is not None:
            kwargs["guidelines"] = self.provider(libelles).with_config(**spec.guideline.__dict__)
        if spec.explore_fiches:
            kwargs["fiche_index"] = self.index()
        if spec.explore_skills:
            kwargs["skills"] = self.skills(spec.skills_set)
        if spec.skill_hints:
            kwargs["skill_hints"] = True
        verifier = MatchVerifier(self.graph, mode=spec.mode, **kwargs)
        verifier.replicate = spec.replicate
        return verifier


def expand_variants(arg: str) -> list[str]:
    """Noms de variantes ou de groupes (cf. GROUPS), séparés par des virgules."""
    names: list[str] = []
    for item in (v.strip() for v in arg.split(",")):
        for name in GROUPS.get(item, [item] if item else []):
            if name not in VARIANTS:
                raise ValueError(f"variante inconnue : {name!r} (connues : {sorted(VARIANTS)})")
            if name not in names:
                names.append(name)
    return names


def checkpoint_path(run_dir: str, variant: str) -> str:
    return os.path.join(run_dir, f"{variant}.checkpoint.jsonl")


def build_sample(
    pairs: pl.DataFrame,
    reference: pl.DataFrame | None,
    n_samples: int,
    seed: int,
    exclude: pl.DataFrame | None = None,
    population: str = "holdout",
) -> pl.DataFrame:
    """Paires stratifiées sur le run de référence, avec leur poids.

    `reference` est le parquet du run complet (mode `json`) ; ses verdicts sont gardés
    dans les colonnes `reference_*` pour mesurer le bruit d'un run à l'autre.
    `exclude` : paires d'un tirage précédent, écartées pour en tirer un second
    disjoint (confirmation). Le poids reste rapporté à la strate entière : un tirage
    au hasard dans le reste est encore un tirage au hasard dans la strate.

    `population` : `holdout`, la partie mise de côté par les conventions (par défaut) ;
    `all`, toutes les paires, découverte comprise. Ne convient qu'aux variantes qui ne
    lisent aucune convention tirée de la partie découverte (aucune ne le fait à ce
    jour : les fiches et les skills viennent des consignes SIRENE et des notices).
    La colonne `part` (`holdout` / `decouverte`) permet de comparer les deux parties.
    `n_samples` ≤ 0 : toutes les paires de la population, poids 1.
    """
    if reference is None:
        # pas de run de référence (jeu jamais passé au vérificateur) : colonnes vides,
        # strates sur le seul code humain (erreur / juste, pas de `serre`)
        reference = pairs.select(KEY).with_columns(
            pl.lit(None, pl.Boolean).alias("match_verifier_verdict"),
            *(
                pl.lit(None, pl.Float64).alias(f"match_verifier_{c}")
                for c in ("match_score", "alternative_score", "p_match", "duration_s")
            ),
            pl.lit(None, pl.Utf8).alias("match_verifier_alternative_code"),
        )
    ref = reference.select(
        "libelle",
        "current_code",
        "expected_code",
        pl.col("match_verifier_verdict").alias("reference_verdict"),
        pl.col("match_verifier_match_score").alias("reference_match_score"),
        pl.col("match_verifier_alternative_code").alias("reference_alternative_code"),
        pl.col("match_verifier_alternative_score").alias("reference_alternative_score"),
        pl.col("match_verifier_p_match").alias("reference_p_match"),
        pl.col("match_verifier_duration_s").alias("reference_duration_s"),
    )
    if population not in POPULATIONS:
        raise ValueError(f"population inconnue : {population!r} (connues : {POPULATIONS})")
    holdout = pairs.with_columns(
        pl.when(pl.col("libelle").map_elements(is_holdout, return_dtype=pl.Boolean))
        .then(pl.lit("holdout"))
        .otherwise(pl.lit("decouverte"))
        .alias("part")
    )
    if population == "holdout":
        holdout = holdout.filter(pl.col("part") == "holdout")
    holdout = holdout.join(ref, on=KEY, how="inner")
    gap = (pl.col("reference_match_score") - pl.col("reference_alternative_score")).abs()
    holdout = holdout.with_columns(
        pl.when(gap < ALTERNATIVE_WINS_MARGIN)
        .then(pl.lit("serre"))
        .when(~pl.col("expected_match"))
        .then(pl.lit("erreur"))
        .otherwise(pl.lit("juste"))
        .alias("stratum")
    )
    per_stratum = n_samples // len(STRATA)
    parts = []
    for stratum in STRATA:
        group = holdout.filter(pl.col("stratum") == stratum)
        size = len(group)
        if exclude is not None:
            group = group.join(exclude.select(KEY), on=KEY, how="anti")
        n = len(group) if n_samples <= 0 else min(per_stratum, len(group))
        parts.append(
            group.sample(n=n, seed=seed).with_columns(
                pl.lit(size / n if n else 0.0).alias("weight"),
                pl.lit(size).alias("stratum_size"),
            )
        )
    return pl.concat(parts)


def _verifier_fingerprint(verifier: MatchVerifier) -> str:
    """Instructions et schéma de sortie : deux vérificateurs au même message utilisateur
    mais à la règle de décision différente ne font pas le même appel."""
    cached = getattr(verifier, "_fingerprint", None)
    if cached is None:
        text = verifier.get_instructions() + json.dumps(
            verifier.get_output_type().model_json_schema(), sort_keys=True
        )
        skills = getattr(verifier, "skills", None)
        if skills is not None:  # le corps des skills n'est pas dans les instructions
            text += "".join(s.body for s in skills.skills.values())
        cached = hashlib.sha256(text.encode()).hexdigest()[:16]
        verifier._fingerprint = cached
    return cached


def prompt_hash(verifier: MatchVerifier, row: dict) -> str:
    """Empreinte du prompt qu'un vérificateur en mode `json` enverrait pour cette
    paire, consignes comprises : deux variantes de même empreinte font le même appel."""
    inp = MatchVerificationInput(activity=row["libelle"], code=row["current_code"])
    guideline = (
        verifier.guidelines.lookup(row["libelle"], row["current_code"])
        if verifier.guidelines is not None
        else None
    )
    prompt = verifier.build_prompt(inp, guideline=guideline)
    salt = f"|replicate={getattr(verifier, 'replicate', 0)}|{_verifier_fingerprint(verifier)}"
    return hashlib.sha256((prompt + salt).encode()).hexdigest()[:16]


def _row_key(row: dict) -> tuple:
    return tuple(row[k] for k in KEY)


def replay_cascade(run_dir: str, variant: str) -> dict:
    """Écrit le checkpoint d'une variante en cascade à partir de ceux de `json` et
    d'`explore_skills`, sans appel : le premier vérificateur ne voit jamais le second,
    donc rejouer ses verdicts revient à faire tourner la cascade. Durée : celle de
    `json`, plus celle d'`explore_skills` quand la ligne est reprise."""
    from src.agents.closers.cascade import should_escalate

    spec = VARIANTS[variant]
    trigger = spec.cascade
    if trigger is None:
        raise ValueError(f"{variant} n'est pas une variante en cascade")

    def read(name: str) -> dict[tuple, dict]:
        rows = {}
        with open(checkpoint_path(run_dir, name)) as f:
            for line in f:
                row = json.loads(line)
                rows[_row_key(row)] = row
        return rows

    fast, slow = read("json"), read(spec.slow)
    out, escalated, missing = [], 0, 0
    for key, first in fast.items():
        if not should_escalate(
            trigger, first["verdict"], first["match_score"], first["alternative_score"]
        ):
            out.append({**first, "escalated": False, "shared_from": None, "prompt_hash": None})
            continue
        second = slow.get(key)
        if second is None:
            missing += 1
            continue
        escalated += 1
        out.append(
            {
                **second,
                "duration_s": first["duration_s"] + second["duration_s"],
                "escalated": True,
                "shared_from": None,
                "prompt_hash": None,
            }
        )
    with open(checkpoint_path(run_dir, variant), "w") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"rows": len(out), "escalated": escalated, "missing": missing}


# Déclencheurs balayés par `cascade-sweep` : `json` rejette, ou accepte avec un
# `p_match` sous le seuil (quasi binaire : seuils en échelle log), ou avec un écart de
# scores (code jugé − alternative) sous le seuil ; `serre` correspond à l'écart 20.
SWEEP_P_MATCH = (0.9, 0.99, 0.999, 0.9999, 0.99999)
SWEEP_GAP = (0, 5, 10, 15, 20, 30, 40)
SWEEP_FILENAME = "cascade_sweep.md"


def cascade_sweep_rows(run_dir: str, slow: str = "explore_skills") -> pl.DataFrame:
    """Une ligne par (paire, déclencheur) : le verdict qu'aurait rendu la cascade `json`
    puis `slow` avec ce déclencheur, rejoué sans appel depuis les deux checkpoints.

    Variantes produites : `json`, `slow`, `rejet` (= cascade_rejet), `p<seuil`,
    `ecart<seuil`. Durée : `json`, plus `slow` quand la ligne est reprise."""
    cols = ["verdict", "match_score", "alternative_score", "p_match", "duration_s"]
    fast = pl.read_ndjson(checkpoint_path(run_dir, "json"), infer_schema_length=None).select(
        *KEY, *cols, "alternative_code"
    )
    second = pl.read_ndjson(checkpoint_path(run_dir, slow), infer_schema_length=None).select(
        *KEY,
        *(pl.col(c).alias(f"slow_{c}") for c in ("verdict", "duration_s", "alternative_code")),
    )
    j = fast.join(second, on=KEY, how="inner")
    gap = pl.col("match_score") - pl.col("alternative_score")
    rules: dict[str, pl.Expr] = {"rejet": pl.lit(False)}
    rules |= {f"p<{t}": pl.col("p_match") < t for t in SWEEP_P_MATCH}
    rules |= {f"ecart<{g}": gap < g for g in SWEEP_GAP}
    frames = [
        j.select(
            *KEY,
            pl.lit("json").alias("variant"),
            "verdict",
            "alternative_code",
            "duration_s",
            pl.lit(False).alias("escalated"),
        ),
        j.select(
            *KEY,
            pl.lit(slow).alias("variant"),
            pl.col("slow_verdict").alias("verdict"),
            pl.col("slow_alternative_code").alias("alternative_code"),
            (pl.col("slow_duration_s")).alias("duration_s"),
            pl.lit(True).alias("escalated"),
        ),
    ]
    for name, extra in rules.items():
        up = ~pl.col("verdict") | extra
        frames.append(
            j.select(
                *KEY,
                pl.lit(name).alias("variant"),
                pl.when(up)
                .then(pl.col("slow_verdict"))
                .otherwise(pl.col("verdict"))
                .alias("verdict"),
                pl.when(up)
                .then(pl.col("slow_alternative_code"))
                .otherwise(pl.col("alternative_code"))
                .alias("alternative_code"),
                (
                    pl.col("duration_s")
                    + pl.when(up).then(pl.col("slow_duration_s")).otherwise(0.0)
                ).alias("duration_s"),
                up.alias("escalated"),
            )
        )
    return pl.concat(frames, how="diagonal_relaxed")


def cascade_sweep(run_dir: str, slow: str = "explore_skills", draws: int = 1000) -> str:
    """Balaye les déclencheurs de la cascade (cf. cascade_sweep_rows), écrit
    cascade_sweep.md (agrégé) et renvoie son texte. Chaque déclencheur est comparé à
    `slow` seul par bootstrap apparié."""
    sample = pl.read_parquet(os.path.join(run_dir, SAMPLE_FILENAME))
    base = sample.select(*KEY, "expected_match", "stratum", "weight")
    df = cascade_sweep_rows(run_dir, slow).join(base, on=KEY, how="inner")
    names = list(dict.fromkeys(df["variant"].to_list()))
    lines = [
        "# Cascade : balayage du déclencheur (rejoué sans appel)",
        "",
        f"Run : `{run_dir}`. `json` partout, `{slow}` quand le déclencheur se lève. "
        "`rejet` : `json` rejette (= `cascade_rejet`) ; `p<s` : rejette, ou accepte avec "
        "`p_match` < s ; `ecart<g` : rejette, ou accepte avec un écart de scores (code jugé "
        "− alternative) < g (`ecart<20` = `cascade_serre`). Écarts à "
        f"`{slow}` seul : bootstrap apparié, {draws} tirages, intervalle à "
        f"{BOOTSTRAP_LEVEL:.0%}.",
        "",
        "| Déclencheur | Reprises | Durée moyenne | Rappel des erreurs | Rejets à tort | "
        f"Précision des signalements | Verdicts justes | Rappel − {slow} | "
        f"Rejets à tort − {slow} |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    out = {}
    for name in names:
        part = df.filter(pl.col("variant") == name)
        m = variant_metrics(part, weighted=True)
        m["escalated_rate"] = float(part["escalated"].mean())
        b = paired_bootstrap(df, name, slow, draws=draws) if name != slow else {}
        out[name] = {"metrics": m, "bootstrap": b}

        def ci(key: str) -> str:
            if not b:
                return "—"
            x = b[key]
            return f"{100 * x['diff']:+.1f} [{100 * x['ci_low']:+.1f} ; {100 * x['ci_high']:+.1f}]"

        lines.append(
            f"| {name} | {_pct(m['escalated_rate'])} | {_sec(m['duration_mean_s'])} | "
            f"{_pct(m['error_recall'])} | {_pct(m['false_rejection_rate'])} | "
            f"{_pct(m['flag_precision'])} | {_pct(m['verdict_accuracy'])} | "
            f"{ci('error_recall')} | {ci('false_rejection_rate')} |"
        )
    lines += [
        "",
        "_Version agrégée, sans aucun libellé (données soumises au secret statistique)._",
        "",
    ]
    text = "\n".join(lines)
    with open(os.path.join(run_dir, SWEEP_FILENAME), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(run_dir, "cascade_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    return text


async def run_variants(
    sample: pl.DataFrame,
    verifiers: dict[str, MatchVerifier],
    run_dir: str,
    concurrency: int,
    resume: bool,
    seed: int,
) -> None:
    """Fait passer chaque variante sur chaque paire, appels entrelacés.

    En mode `json`, les (variante, paire) de même prompt partagent un seul appel (cf.
    prompt_hash), y compris avec un verdict déjà présent dans un checkpoint.
    """
    rows = sample.select(KEY).to_dicts()
    done: dict[str, dict[tuple, dict]] = {}
    sinks = {}
    for variant in verifiers:
        path = checkpoint_path(run_dir, variant)
        done[variant] = {}
        if resume and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    done[variant][_row_key(entry)] = entry
        sinks[variant] = open(path, "a" if resume else "w", encoding="utf-8")

    def write(variant: str, entry: dict) -> None:
        sinks[variant].write(json.dumps(entry, ensure_ascii=False) + "\n")
        sinks[variant].flush()
        done[variant][_row_key(entry)] = entry

    json_family = [v for v in verifiers if verifiers[v].mode == "json"]
    hashes: dict[tuple, str] = {}
    for variant in json_family:
        for row in rows:
            hashes[(variant, _row_key(row))] = prompt_hash(verifiers[variant], row)

    # Verdicts déjà connus, par empreinte de prompt.
    known: dict[str, tuple[str, dict]] = {}
    for variant in json_family:
        for key, entry in done[variant].items():
            known.setdefault(hashes[(variant, key)], (variant, entry))

    groups: dict[object, list[tuple[str, dict]]] = {}
    shared = 0
    for variant in verifiers:
        for row in rows:
            key = _row_key(row)
            if key in done[variant]:
                continue
            if variant in json_family:
                h = hashes[(variant, key)]
                if h in known:
                    source, entry = known[h]
                    # Clé de la ligne courante : deux lignes de même prompt peuvent
                    # différer par le code attendu (même libellé, même code jugé,
                    # deux codes humains).
                    write(
                        variant,
                        {**entry, **row, "prompt_hash": h, "shared_from": source},
                    )
                    shared += 1
                    continue
                groups.setdefault(h, []).append((variant, row))
            else:
                groups[(variant, key)] = [(variant, row)]

    # Paires dans un ordre aléatoire, toutes les variantes d'une paire à la suite : elles
    # tournent ensemble (même charge de l'endpoint), et un run interrompu laisse des
    # paires jugées par toutes les variantes, comparables entre elles.
    rank = list(range(len(rows)))
    random.Random(seed).shuffle(rank)
    order = {_row_key(row): r for row, r in zip(rows, rank)}
    jobs = sorted(groups.values(), key=lambda m: order[_row_key(m[0][1])])
    total = len(jobs)
    logger.info(
        f"{total} appels à faire ({len(rows)} paires × {len(verifiers)} variantes ; "
        f"{shared} verdicts repris d'un prompt identique)"
    )
    semaphore = asyncio.Semaphore(concurrency)
    session_id = f"compare_verifier_variants-{os.path.basename(os.path.dirname(run_dir))}"
    counter = {"n": 0}

    async def handle(members: list[tuple[str, dict]]) -> None:
        variant, row = members[0]
        verifier = verifiers[variant]
        text, code = row["libelle"], row["current_code"]

        async def call():
            with propagate_attributes(
                session_id=session_id,
                metadata={"row_id": row_id_for(text, code), "variant": variant},
                tags=["eval", "compare_verifier_variants", variant],
            ):
                return await verifier(MatchVerificationInput(activity=text, code=code))

        async with semaphore:
            start = time.perf_counter()
            verification = await call_with_retries(call, _MAX_ATTEMPTS, f"{variant} {text!r}")
            duration = time.perf_counter() - start
        counter["n"] += 1
        if verification is None:
            logger.warning(f"[{variant}] abandon après {_MAX_ATTEMPTS} essais : {text!r}")
            return
        entry = {
            **row,
            "verdict": verification.is_match,
            "match_score": verification.match_score,
            "alternative_code": verification.alternative_code,
            "alternative_score": verification.alternative_score,
            "explanation": verification.explanation,
            "p_match": verification.p_match,
            "tool_call_count": verification.tool_call_count,
            "tools_used": getattr(verification, "tools_used", None),
            "escalated": getattr(verification, "escalated", None),
            "second_pass": verification.second_pass,
            "attempt_count": verification.attempt_count,
            "guideline_fiches": verification.guideline_fiches,
            "guideline_score": verification.guideline_score,
            "duration_s": duration,
        }
        for member_variant, member_row in members:
            h = hashes.get((member_variant, _row_key(member_row)))
            first = member_variant == variant and _row_key(member_row) == _row_key(row)
            write(
                member_variant,
                {
                    **entry,
                    **member_row,
                    "prompt_hash": h,
                    "shared_from": None if first else variant,
                },
            )
        logger.info(
            f"{counter['n']}/{total} [{'+'.join(v for v, _ in members)}] {duration:5.1f}s "
            f"{code} -> {'ok' if verification.is_match else 'rejet'} "
            f"(alt {verification.alternative_code}, outils {verification.tool_call_count}, "
            f"fiches {verification.guideline_fiches})"
        )

    try:
        await asyncio.gather(*(handle(m) for m in jobs))
    finally:
        for sink in sinks.values():
            sink.close()


def collect(run_dir: str, sample: pl.DataFrame, variants: list[str]) -> pl.DataFrame:
    """Une ligne par (paire, variante), référence comprise, avec strate et poids."""
    # `part` : absente des échantillons tirés avant l'option --population
    base = sample.select(
        *KEY, "expected_match", "stratum", "weight", *(["part"] if "part" in sample.columns else [])
    )
    has_reference = sample["reference_verdict"].is_not_null().any()
    frames = [
        sample.select(
            *KEY,
            pl.lit(REFERENCE).alias("variant"),
            pl.col("reference_verdict").alias("verdict"),
            pl.col("reference_match_score").alias("match_score"),
            pl.col("reference_alternative_code").alias("alternative_code"),
            pl.col("reference_alternative_score").alias("alternative_score"),
            pl.col("reference_p_match").alias("p_match"),
            pl.col("reference_duration_s").alias("duration_s"),
        )
    ]
    if not has_reference:
        frames = []
    for variant in variants:
        path = checkpoint_path(run_dir, variant)
        if not os.path.exists(path):
            continue
        df = pl.read_ndjson(path, infer_schema_length=None)
        frames.append(
            df.select(
                *KEY,
                pl.lit(variant).alias("variant"),
                "verdict",
                "match_score",
                "alternative_code",
                "alternative_score",
                "p_match",
                "duration_s",
                *(
                    c
                    for c in (
                        "explanation",
                        "tool_call_count",
                        "tools_used",
                        "escalated",
                        "second_pass",
                        "guideline_fiches",
                        "guideline_score",
                        "shared_from",
                    )
                    if c in df.columns
                ),
            )
        )
    return pl.concat(frames, how="diagonal_relaxed").join(base, on=KEY, how="inner")


def _weighted_rate(df: pl.DataFrame, num: pl.Expr, den: pl.Expr) -> float:
    d = df.select((pl.col("weight") * den.cast(pl.Float64)).sum()).item()
    n = df.select((pl.col("weight") * (num & den).cast(pl.Float64)).sum()).item()
    return n / d if d else float("nan")


def variant_metrics(df: pl.DataFrame, weighted: bool) -> dict:
    """Métriques d'un vérificateur sur un ensemble de paires (vérité exacte)."""
    if not weighted:
        df = df.with_columns(pl.lit(1.0).alias("weight"))
    error = ~pl.col("expected_match")
    rejected = ~pl.col("verdict")
    caught = df.filter(~pl.col("expected_match") & ~pl.col("verdict"))
    recovered = caught.with_columns(
        pl.struct("alternative_code", "expected_code")
        .map_elements(
            lambda r: is_within_branch(r["alternative_code"], r["expected_code"]),
            return_dtype=pl.Boolean,
        )
        .alias("recovered")
    )
    out = {
        "n": len(df),
        "error_recall": _weighted_rate(df, rejected, error),
        "false_rejection_rate": _weighted_rate(df, rejected, ~error),
        # part des codes signalés (rejetés), et part des signalements qui portent sur
        # une vraie erreur
        "flag_rate": _weighted_rate(df, rejected, pl.lit(True)),
        "flag_precision": _weighted_rate(df, error, rejected),
        "verdict_accuracy": _weighted_rate(
            df, pl.col("verdict") == pl.col("expected_match"), pl.lit(True)
        ),
        "alternative_recovers_expected": _weighted_rate(
            recovered, pl.col("recovered"), pl.lit(True)
        )
        if len(recovered)
        else float("nan"),
        "duration_mean_s": df["duration_s"].mean(),
        "duration_p90_s": df["duration_s"].quantile(0.9),
    }
    if "tool_call_count" in df.columns and df["tool_call_count"].drop_nulls().len():
        out["notice_read_rate"] = (df["tool_call_count"].drop_nulls() > 0).mean()
        out["tool_call_mean"] = df["tool_call_count"].drop_nulls().mean()
    if "escalated" in df.columns and df["escalated"].drop_nulls().len():
        out["escalated_rate"] = df["escalated"].drop_nulls().mean()
    if "second_pass" in df.columns and df["second_pass"].drop_nulls().len():
        out["second_pass_rate"] = df["second_pass"].drop_nulls().mean()
    if "guideline_fiches" in df.columns and df["guideline_fiches"].drop_nulls().len():
        out["guideline_shown_rate"] = df["guideline_fiches"].is_not_null().mean()
    if "shared_from" in df.columns:
        out["shared_rate"] = df["shared_from"].is_not_null().mean()
    return out


def paired_changes(df: pl.DataFrame, variant: str, against: str) -> dict:
    """Verdicts qui changent entre deux variantes, sur les paires jugées par les deux :
    corrigés (faux → juste) et cassés (juste → faux). Un verdict est juste quand il
    rejette un code faux ou accepte un code juste."""
    a = df.filter(pl.col("variant") == against).select(*KEY, pl.col("verdict").alias("a"))
    b = df.filter(pl.col("variant") == variant).select(
        *KEY, "expected_match", "stratum", pl.col("verdict").alias("b")
    )
    j = a.join(b, on=KEY, how="inner").with_columns(
        (pl.col("a") == pl.col("expected_match")).alias("a_ok"),
        (pl.col("b") == pl.col("expected_match")).alias("b_ok"),
    )
    fixed = j.filter(~pl.col("a_ok") & pl.col("b_ok"))
    broken = j.filter(pl.col("a_ok") & ~pl.col("b_ok"))
    return {
        "n": len(j),
        "changed": int((j["a"] != j["b"]).sum()),
        "fixed": len(fixed),
        "broken": len(broken),
        "by_stratum": {
            s: {
                "fixed": int((fixed["stratum"] == s).sum()),
                "broken": int((broken["stratum"] == s).sum()),
            }
            for s in STRATA
        },
    }


BOOTSTRAP_METRICS = ("error_recall", "false_rejection_rate", "flag_precision", "verdict_accuracy")


def paired_bootstrap(
    df: pl.DataFrame,
    variant: str,
    against: str,
    draws: int = BOOTSTRAP_DRAWS,
    level: float = BOOTSTRAP_LEVEL,
    seed: int = 0,
) -> dict:
    """Écart `variant` − `against` sur les paires jugées par les deux, avec un
    intervalle de confiance par bootstrap apparié.

    Chaque tirage rééchantillonne les paires avec remise, strate par strate (les poids
    restent ceux du tirage) ; les deux variantes sont mesurées sur les mêmes paires
    tirées, si bien que l'intervalle ne porte que sur l'écart, pas sur le niveau commun.
    L'intervalle est celui des percentiles. Il mesure l'incertitude due à l'échantillon
    de paires, pas le bruit d'un run à l'autre (cf. les variantes `_rep`).
    """
    import numpy as np

    a = df.filter(pl.col("variant") == against).select(*KEY, pl.col("verdict").alias("a"))
    j = (
        df.filter(pl.col("variant") == variant)
        .select(*KEY, "expected_match", "stratum", "weight", pl.col("verdict").alias("b"))
        .join(a, on=KEY, how="inner")
    )
    if not len(j):
        return {}
    rng = np.random.default_rng(seed)
    # counts[d, i] : nombre de fois où la paire i est tirée au tirage d
    counts = np.zeros((draws, len(j)))
    strata = j["stratum"].to_numpy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        counts[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=draws)
    w = j["weight"].to_numpy().astype(float)
    err = ~j["expected_match"].to_numpy()

    def rates(verdict: np.ndarray, c: np.ndarray) -> dict[str, np.ndarray]:
        rej = ~verdict
        cw = c * w

        def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
            d = cw @ den.astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                return (cw @ (num & den).astype(float)) / d

        ones = np.ones(len(j), dtype=bool)
        return {
            "error_recall": ratio(rej, err),
            "false_rejection_rate": ratio(rej, ~err),
            "flag_precision": ratio(err, rej),
            "verdict_accuracy": ratio(verdict == ~err, ones),
        }

    va, vb = j["a"].to_numpy(), j["b"].to_numpy()
    point_a, point_b = rates(va, np.ones((1, len(j)))), rates(vb, np.ones((1, len(j))))
    boot_a, boot_b = rates(va, counts), rates(vb, counts)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    out = {"n": len(j), "level": level, "draws": draws}
    for m in BOOTSTRAP_METRICS:
        diff = boot_b[m] - boot_a[m]
        diff = diff[~np.isnan(diff)]
        out[m] = {
            "against": float(point_a[m][0]),
            "variant": float(point_b[m][0]),
            "diff": float(point_b[m][0] - point_a[m][0]),
            "ci_low": float(np.quantile(diff, lo)) if len(diff) else float("nan"),
            "ci_high": float(np.quantile(diff, hi)) if len(diff) else float("nan"),
        }
    return out


def summarize(df: pl.DataFrame, variants: list[str], fiches: pl.DataFrame | None = None) -> dict:
    order = [REFERENCE, *variants]
    summary = {"variants": {}, "changes": {}, "sweeps": {}, "relevance": {}}
    for variant in order:
        part = df.filter(pl.col("variant") == variant)
        if not len(part):
            continue
        summary["variants"][variant] = {
            "weighted": variant_metrics(part, weighted=True),
            "by_stratum": {
                s: variant_metrics(part.filter(pl.col("stratum") == s), weighted=False)
                for s in STRATA
                if len(part.filter(pl.col("stratum") == s))
            },
        }
    parts = [p for p in PARTS if (df["part"] == p).any()] if "part" in df.columns else []
    if len(parts) > 1:
        summary["by_part"] = {
            variant: {
                p: variant_metrics(
                    df.filter((pl.col("variant") == variant) & (pl.col("part") == p)),
                    weighted=True,
                )
                for p in parts
            }
            for variant in order
            if variant in summary["variants"]
        }
    summary["bootstrap"] = {}
    for variant, against in BOOTSTRAP_PAIRS:
        if variant in summary["variants"] and against in summary["variants"]:
            name = f"{variant}_vs_{against}"
            summary["bootstrap"][name] = {"all": paired_bootstrap(df, variant, against)}
            for p in parts if len(parts) > 1 else []:
                summary["bootstrap"][name][p] = paired_bootstrap(
                    df.filter(pl.col("part") == p), variant, against
                )
    for variant in variants:
        if variant != "json" and variant in summary["variants"]:
            summary["changes"][f"{variant}_vs_json"] = paired_changes(df, variant, "json")
    if "cascade_rejet" in summary["variants"] and "explore_skills" in summary["variants"]:
        summary["changes"]["cascade_rejet_vs_explore_skills"] = paired_changes(
            df, "cascade_rejet", "explore_skills"
        )
    if "json" in summary["variants"]:
        if REFERENCE in summary["variants"]:
            summary["changes"]["json_vs_reference"] = paired_changes(df, "json", REFERENCE)
        for variant in variants:
            if VARIANTS[variant].guideline and variant in summary["variants"]:
                summary["sweeps"][variant] = threshold_sweep(df, variant)
                if fiches is not None:
                    summary["relevance"][variant] = relevance_breakdown(df, variant, fiches)
    return summary


def _against_json(df: pl.DataFrame, variant: str) -> pl.DataFrame:
    """Les paires d'une variante, avec le verdict `json` à côté."""
    base = df.filter(pl.col("variant") == "json").select(
        *KEY,
        pl.col("verdict").alias("json_verdict"),
        pl.col("alternative_code").alias("json_alternative_code"),
        pl.col("duration_s").alias("json_duration_s"),
    )
    return df.filter(pl.col("variant") == variant).join(base, on=KEY, how="inner")


def threshold_sweep(df: pl.DataFrame, variant: str) -> list[dict]:
    """La variante rejouée à des seuils plus hauts : sous le seuil, la paire garde le
    verdict `json` (aucune fiche montrée). Aucun nouvel appel."""
    j = _against_json(df, variant)
    if not len(j) or "guideline_score" not in j.columns:
        return []
    out = []
    for t in SWEEP_THRESHOLDS:
        shown = pl.col("guideline_score").fill_null(-1.0) >= t
        eff = j.with_columns(
            pl.when(shown)
            .then(pl.col("verdict"))
            .otherwise(pl.col("json_verdict"))
            .alias("verdict"),
            pl.when(shown)
            .then(pl.col("alternative_code"))
            .otherwise(pl.col("json_alternative_code"))
            .alias("alternative_code"),
            pl.when(shown)
            .then(pl.col("duration_s"))
            .otherwise(pl.col("json_duration_s"))
            .alias("duration_s"),
            shown.alias("shown"),
        )
        ok_json = pl.col("json_verdict") == pl.col("expected_match")
        ok_eff = pl.col("verdict") == pl.col("expected_match")
        out.append(
            {
                "threshold": t,
                "shown_rate": float(eff["shown"].mean()),
                "fixed": int(eff.filter(~ok_json & ok_eff).height),
                "broken": int(eff.filter(ok_json & ~ok_eff).height),
                **variant_metrics(eff, weighted=True),
            }
        )
    return out


def relevance_breakdown(df: pl.DataFrame, variant: str, fiches: pl.DataFrame) -> list[dict]:
    """Verdicts corrigés / cassés selon ce que cite la première fiche montrée : le code
    humain, le code jugé, les deux, ou aucun. Dit si l'effet vient des fiches qui
    parlent du cas, ou d'un changement d'humeur du modèle face à n'importe quel texte."""
    j = _against_json(df, variant)
    if not len(j) or "guideline_fiches" not in j.columns:
        return []
    codes = {r["fiche_id"]: (r["codes"], r["classes"]) for r in fiches.iter_rows(named=True)}

    def category(row) -> str:
        shown = row["guideline_fiches"]
        if not shown:
            return "sans fiche"
        c, k = codes.get(shown[0], ([], []))
        human = cites(c, k, row["expected_code"])
        judged = cites(c, k, row["current_code"])
        if row["expected_match"]:
            return "cite le code (juste)" if judged else "ne cite pas le code (juste)"
        if human and not judged:
            return "cite le code humain seul"
        if human and judged:
            return "cite les deux codes"
        if judged:
            return "cite le code jugé seul"
        return "ne cite aucun des deux"

    j = j.with_columns(
        pl.struct("guideline_fiches", "expected_code", "current_code", "expected_match")
        .map_elements(category, return_dtype=pl.Utf8)
        .alias("category"),
        (pl.col("json_verdict") == pl.col("expected_match")).alias("ok_json"),
        (pl.col("verdict") == pl.col("expected_match")).alias("ok_variant"),
    )
    return (
        j.group_by("category")
        .agg(
            pl.len().alias("n"),
            (~pl.col("ok_json") & pl.col("ok_variant")).sum().alias("fixed"),
            (pl.col("ok_json") & ~pl.col("ok_variant")).sum().alias("broken"),
        )
        .sort("category")
        .to_dicts()
    )


def review_rows(df: pl.DataFrame, variants: list[str], fiches: pl.DataFrame) -> pl.DataFrame:
    """Paires dont une variante avec fiches change le verdict `json`, pour relecture
    (contient des libellés : reste en local)."""
    titles = dict(zip(fiches["fiche_id"], fiches["title"]))
    base = df.filter(pl.col("variant") == "json").select(
        *KEY,
        pl.col("verdict").alias("json_verdict"),
        pl.col("alternative_code").alias("json_alternative_code"),
        pl.col("explanation").alias("json_explanation"),
    )
    frames = []
    for variant in variants:
        if not VARIANTS[variant].guideline:
            continue
        part = df.filter(pl.col("variant") == variant).join(base, on=KEY, how="inner")
        part = part.filter(pl.col("verdict") != pl.col("json_verdict"))
        if len(part):
            frames.append(part)
    if not frames:
        return pl.DataFrame()
    out = pl.concat(frames, how="diagonal_relaxed")
    return out.with_columns(
        (pl.col("verdict") == pl.col("expected_match")).alias("variant_ok"),
        pl.col("guideline_fiches")
        .map_elements(
            lambda ids: [titles.get(i, i) for i in ids] if ids is not None else None,
            return_dtype=pl.List(pl.Utf8),
        )
        .alias("guideline_titles"),
    ).select(
        "variant",
        "stratum",
        *KEY,
        "expected_match",
        "json_verdict",
        "verdict",
        "variant_ok",
        "guideline_titles",
        "guideline_score",
        "json_alternative_code",
        "alternative_code",
        "json_explanation",
        "explanation",
    )


def _pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}%"


def _sec(x) -> str:
    return "—" if x is None or x != x else f"{x:.1f} s"


_BOOTSTRAP_LABELS = {
    "error_recall": "Rappel des erreurs",
    "false_rejection_rate": "Rejets à tort",
    "flag_precision": "Précision des signalements",
    "verdict_accuracy": "Verdicts justes",
}


def _fmt_diff(m: dict) -> str:
    """« 34,1 % vs 41,0 % : −6,9 [−9,0 ; −4,8] » (écart en points)."""

    def pts(x: float) -> str:
        return "—" if x != x else f"{100 * x:+.1f}"

    return (
        f"{_pct(m['variant'])} vs {_pct(m['against'])} : {pts(m['diff'])} "
        f"[{pts(m['ci_low'])} ; {pts(m['ci_high'])}]"
    )


def render_report(summary: dict, sample: pl.DataFrame, run_dir: str) -> str:
    sizes = (
        sample.group_by("stratum")
        .agg(pl.len().alias("n"), pl.col("stratum_size").first())
        .sort("stratum")
    )
    whole = "part" in sample.columns and (sample["part"] == "decouverte").any()
    population = (
        "Toutes les paires (parties découverte et mise de côté)"
        if whole
        else "Paires mises de côté (`conventions_naf2008.is_holdout`)"
    )
    if not sample["reference_verdict"].is_not_null().any():
        population += (
            " ; jeu sans run de référence : strates sur le seul code humain, pas de strate `serre`"
        )
    lines = [
        "# MatchVerifier : comparaison de variantes (modes de rendu, fiches de consignes), NAF 2008",
        "",
        f"Run : `{run_dir}`. {population}, strates définies sur le run de référence. "
        "Vérité exacte (même sous-classe). "
        "Méthode : cf. `src.evaluation.compare_verifier_variants`.",
        "",
        "| Strate | Paires tirées | Taille dans la population |",
        "|---|---|---|",
        *[f"| {r['stratum']} | {r['n']} | {r['stratum_size']} |" for r in sizes.to_dicts()],
        "",
        "## Résultats pondérés (ramenés à la population)",
        "",
        "Codes signalés : part des codes rejetés. Précision des signalements : part des "
        "rejets qui portent sur une vraie erreur.",
        "",
        "| Variante | Rappel des erreurs | Rejets à tort | Codes signalés | Précision des "
        "signalements | Alternative = humain (erreurs détectées) | Durée moyenne | Durée p90 "
        "| Appelle get_notices | Second passage | Fiche montrée | Appel partagé |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for variant, m in summary["variants"].items():
        w = m["weighted"]
        lines.append(
            f"| {variant} | {_pct(w['error_recall'])} | {_pct(w['false_rejection_rate'])} | "
            f"{_pct(w.get('flag_rate'))} | {_pct(w.get('flag_precision'))} | "
            f"{_pct(w['alternative_recovers_expected'])} | {_sec(w['duration_mean_s'])} | "
            f"{_sec(w['duration_p90_s'])} | {_pct(w.get('notice_read_rate'))} | "
            f"{_pct(w.get('second_pass_rate'))} | {_pct(w.get('guideline_shown_rate'))} | "
            f"{_pct(w.get('shared_rate'))} |"
        )
    lines += [
        "",
        "`reference` : le run complet existant (mode `json`, commit antérieur). Durée de "
        "la référence mesurée sous une autre charge : à ne pas comparer aux autres.",
        "",
        "## Par strate (non pondéré)",
        "",
        "| Strate | Variante | Paires | Rappel des erreurs | Rejets à tort | "
        "Alternative = humain | Durée moyenne |",
        "|---|---|---|---|---|---|---|",
    ]
    for stratum in STRATA:
        for variant, m in summary["variants"].items():
            s = m["by_stratum"].get(stratum)
            if s:
                lines.append(
                    f"| {stratum} | {variant} | {s['n']} | {_pct(s['error_recall'])} | "
                    f"{_pct(s['false_rejection_rate'])} | "
                    f"{_pct(s['alternative_recovers_expected'])} | {_sec(s['duration_mean_s'])} |"
                )
    lines += [
        "",
        "## Verdicts qui changent (paires jugées par les deux)",
        "",
        "Corrigé : le verdict devient juste ; cassé : il devient faux. "
        "`json_rep_vs_json` mesure le bruit d'un run à l'autre à prompt égal, sur le même "
        "modèle ; `json_vs_reference` compare au run de référence (autre commit, peut-être "
        "autre modèle).",
        "",
        "| Comparaison | Paires | Verdicts changés | Corrigés | Cassés | "
        + " | ".join(f"Corrigés / cassés ({s})" for s in STRATA)
        + " |",
        "|---|---|---|---|---|" + "---|" * len(STRATA),
    ]
    for name, c in summary["changes"].items():
        per = " | ".join(
            f"{c['by_stratum'][s]['fixed']} / {c['by_stratum'][s]['broken']}" for s in STRATA
        )
        lines.append(
            f"| {name} | {c['n']} | {c['changed']} | {c['fixed']} | {c['broken']} | {per} |"
        )
    if summary.get("bootstrap"):
        level = next(iter(summary["bootstrap"].values()))["all"].get("level", BOOTSTRAP_LEVEL)
        lines += [
            "",
            f"## Écarts entre variantes, intervalle de confiance à {level:.0%} (bootstrap apparié)",
            "",
            "Écart = première variante − seconde, en points, sur les paires jugées par les "
            f"deux ; {BOOTSTRAP_DRAWS} tirages des paires avec remise, strate par strate. "
            "L'intervalle couvre l'incertitude due au choix des paires, pas le bruit d'un "
            "run à l'autre.",
            "",
            "| Comparaison | Partie | Paires | "
            + " | ".join(_BOOTSTRAP_LABELS[m] for m in BOOTSTRAP_METRICS)
            + " |",
            "|---|---|---|" + "---|" * len(BOOTSTRAP_METRICS),
        ]
        for name, by_part in summary["bootstrap"].items():
            for part, b in by_part.items():
                if not b:
                    continue
                cells = " | ".join(_fmt_diff(b[m]) for m in BOOTSTRAP_METRICS)
                lines.append(f"| {name} | {part} | {b['n']} | {cells} |")
    if summary.get("by_part"):
        lines += [
            "",
            "## Par partie : découverte et mise de côté",
            "",
            "Aucune variante ne lit de convention tirée de la partie découverte. Un écart "
            "net en faveur de la découverte signalerait que les skills ont été écrits en "
            "regardant ses libellés.",
            "",
            "| Variante | Partie | Paires | Rappel des erreurs | Rejets à tort | Précision des "
            "signalements | Verdicts justes |",
            "|---|---|---|---|---|---|---|",
        ]
        for variant, by_part in summary["by_part"].items():
            for part, m in by_part.items():
                lines.append(
                    f"| {variant} | {part} | {m['n']} | {_pct(m['error_recall'])} | "
                    f"{_pct(m['false_rejection_rate'])} | {_pct(m.get('flag_precision'))} | "
                    f"{_pct(m.get('verdict_accuracy'))} |"
                )
    if summary.get("sweeps"):
        lines += [
            "",
            "## Fiches : effet du seuil de similarité (pondéré)",
            "",
            "Sous le seuil, la paire garde le verdict `json` : aucune fiche n'est montrée. "
            f"Run fait à {RUN_MIN_SCORE:.2f} ; les seuils plus hauts sont rejoués sans appel. "
            "Corrigés / cassés : par rapport à `json`, en nombre de paires (non pondéré).",
            "",
            "| Variante | Seuil | Fiche montrée | Rappel des erreurs | Rejets à tort | "
            "Alternative = humain | Corrigés | Cassés |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for variant, rows in summary["sweeps"].items():
            for r in rows:
                lines.append(
                    f"| {variant} | {r['threshold']:.2f} | {_pct(r['shown_rate'])} | "
                    f"{_pct(r['error_recall'])} | {_pct(r['false_rejection_rate'])} | "
                    f"{_pct(r['alternative_recovers_expected'])} | {r['fixed']} | {r['broken']} |"
                )
    if summary.get("relevance"):
        lines += [
            "",
            "## Fiches : effet selon ce que cite la fiche montrée",
            "",
            "Au seuil du run. Pour un code faux : la première fiche cite-t-elle le code "
            "humain, le code jugé, les deux, aucun ? Pour un code juste : cite-t-elle le "
            "code ? Corrigés / cassés par rapport à `json`.",
            "",
            "| Variante | Ce que cite la fiche | Paires | Corrigés | Cassés |",
            "|---|---|---|---|---|",
        ]
        for variant, rows in summary["relevance"].items():
            for r in rows:
                lines.append(
                    f"| {variant} | {r['category']} | {r['n']} | {r['fixed']} | {r['broken']} |"
                )
    lines += [
        "",
        "_Version agrégée, sans aucun libellé (données soumises au secret statistique)._",
        "",
    ]
    return "\n".join(lines)


def report(run_dir: str, variants: list[str], fiches_path: str = DEFAULT_FICHES) -> None:
    sample = pl.read_parquet(os.path.join(run_dir, SAMPLE_FILENAME))
    df = collect(run_dir, sample, variants)
    df.write_parquet(os.path.join(run_dir, RESULTS_FILENAME))
    fiches = None
    if any(VARIANTS[v].guideline for v in variants) and os.path.exists(fiches_path):
        fiches = pl.read_parquet(fiches_path).drop("embedding", strict=False)
        review = review_rows(df, variants, fiches)
        if len(review):
            review.write_parquet(os.path.join(run_dir, REVIEW_FILENAME))
    summary = summarize(df, variants, fiches)
    with open(os.path.join(run_dir, SUMMARY_FILENAME), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    text = render_report(summary, sample, run_dir)
    with open(os.path.join(run_dir, REPORT_FILENAME), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def import_run(source_dir: str, run_dir: str, variants: list[str]) -> list[str]:
    """Reprend l'échantillon et les checkpoints d'un run précédent (variantes absentes
    du run courant seulement). Renvoie les variantes reprises."""
    os.makedirs(run_dir, exist_ok=True)
    sample = os.path.join(run_dir, SAMPLE_FILENAME)
    if not os.path.exists(sample):
        shutil.copy(os.path.join(source_dir, SAMPLE_FILENAME), sample)
    imported = []
    for variant in variants:
        src = checkpoint_path(source_dir, variant)
        dst = checkpoint_path(run_dir, variant)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
            imported.append(variant)
    if imported:
        path = os.path.join(run_dir, IMPORTED_FILENAME)
        previous = json.load(open(path)) if os.path.exists(path) else {}
        previous.update({v: source_dir for v in imported})
        with open(path, "w") as f:
            json.dump(previous, f, indent=2)
    return imported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="tirer l'échantillon et faire passer les variantes")
    run_p.add_argument("--pairs", default=DEFAULT_PAIRS)
    run_p.add_argument(
        "--reference",
        default=DEFAULT_RESULTS,
        help="run json complet servant aux strates ; « none » : pas de référence",
    )
    run_p.add_argument("--output", default=DEFAULT_OUTPUT)
    run_p.add_argument(
        "--n-samples", type=int, default=300, help="0 : toutes les paires de la population"
    )
    run_p.add_argument(
        "--population",
        choices=POPULATIONS,
        default="holdout",
        help="holdout : partie mise de côté par les conventions ; all : toutes les paires",
    )
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument(
        "--exclude-sample",
        help="sample.parquet d'un run précédent : tirer des paires disjointes (confirmation)",
    )
    run_p.add_argument(
        "--variants",
        default="modes",
        help=f"variantes ou groupes ({', '.join(GROUPS)}), séparés par des virgules",
    )
    run_p.add_argument("--fiches", default=DEFAULT_FICHES)
    run_p.add_argument("--skills", default=None, help="dossier des skills (mode explore)")
    run_p.add_argument("--import-run", help="run précédent dont reprendre échantillon et verdicts")
    run_p.add_argument("--concurrency", type=int, default=8)
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="lancer malgré des modifications non commitées du prompt (dossier -dirty)",
    )

    rep_p = sub.add_parser("report", help="agréger les checkpoints d'un run")
    rep_p.add_argument("--run-dir", required=True)
    rep_p.add_argument("--variants", default="modes")
    rep_p.add_argument("--fiches", default=DEFAULT_FICHES)

    cas_p = sub.add_parser(
        "cascade", help="rejouer les variantes en cascade depuis json et explore_skills"
    )
    cas_p.add_argument("--run-dir", required=True)
    cas_p.add_argument("--variants", default="cascade_rejet,cascade_serre")

    sw_p = sub.add_parser("cascade-sweep", help="balayer le déclencheur de la cascade, sans appel")
    sw_p.add_argument("--run-dir", required=True)
    sw_p.add_argument("--slow", default="explore_skills")
    sw_p.add_argument("--draws", type=int, default=1000)

    args = parser.parse_args()
    if args.command == "cascade-sweep":
        print(cascade_sweep(args.run_dir, args.slow, args.draws))
        return
    try:
        variants = expand_variants(args.variants)
    except ValueError as e:
        parser.error(str(e))

    if args.command == "report":
        report(args.run_dir, variants, args.fiches)
        return
    if args.command == "cascade":
        for variant in variants:
            stats = replay_cascade(args.run_dir, variant)
            logger.info(
                f"{variant} : {stats['rows']} lignes, {stats['escalated']} reprises par "
                f"explore_skills ({stats['escalated'] / max(stats['rows'], 1):.0%}), "
                f"{stats['missing']} sans verdict explore_skills (écartées)"
            )
        return

    assert_clean(
        PROMPT_FILES
        + [
            "src/evaluation/compare_verifier_variants.py",
            "src/guidelines/index.py",
            "src/guidelines/fiches.py",
        ],
        allow_dirty=args.allow_dirty,
    )
    run_dir = os.path.join(args.output, run_subpath(allow_dirty=args.allow_dirty))
    resume = args.resume
    if args.import_run:
        imported = import_run(args.import_run, run_dir, variants)
        logger.info(f"Repris de {args.import_run} : échantillon, {imported or 'aucune variante'}")
        resume = True
    os.makedirs(run_dir, exist_ok=True)
    graph = Graph(neo4j_config)

    sample_path = os.path.join(run_dir, SAMPLE_FILENAME)
    if os.path.exists(sample_path) and resume:
        sample = pl.read_parquet(sample_path)
    else:
        pairs, _ = prepare_expected_pairs(
            pl.read_parquet(args.pairs), graph, "libelle", "apet_finale", "apet_manual"
        )
        exclude = pl.read_parquet(args.exclude_sample) if args.exclude_sample else None
        sample = build_sample(
            pairs,
            None if args.reference == "none" else pl.read_parquet(args.reference),
            args.n_samples,
            args.seed,
            exclude,
            population=args.population,
        )
        sample.write_parquet(sample_path)
    logger.info(
        f"Échantillon : {len(sample)} paires ("
        + ", ".join(f"{s} {int((sample['stratum'] == s).sum())}" for s in STRATA)
        + f") -> {run_dir}"
    )

    factory = VerifierFactory(graph, args.fiches, args.skills)
    libelles = sample["libelle"].to_list()
    verifiers = {variant: factory.build(variant, libelles) for variant in variants}
    asyncio.run(run_variants(sample, verifiers, run_dir, args.concurrency, resume, args.seed))
    report(run_dir, variants, args.fiches)


if __name__ == "__main__":
    main()
