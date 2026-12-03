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

Les sorties contiennent des libellés, sauf report.md, agrégé : elles restent sous
data/eval/verifier_variants_naf2008/ (ignoré par git).

Usage :
    NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants run \
        --n-samples 300 --concurrency 8
    NOMENCLATURE=naf2008 uv run -m src.evaluation.compare_verifier_variants report \
        --run-dir data/eval/verifier_variants_naf2008/<commit>/<modèle>
"""

import argparse
import asyncio
import json
import logging
import os
import random
import time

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
# La référence : le run complet déjà calculé, mode `json`, sur un commit antérieur.
REFERENCE = "reference"

_MAX_ATTEMPTS = 2

KEY = ["libelle", "current_code", "expected_code"]


def checkpoint_path(run_dir: str, variant: str) -> str:
    return os.path.join(run_dir, f"{variant}.checkpoint.jsonl")


def build_sample(
    pairs: pl.DataFrame, reference: pl.DataFrame, n_samples: int, seed: int
) -> pl.DataFrame:
    """Paires mises de côté, stratifiées sur le run de référence, avec leur poids.

    `reference` est le parquet du run complet (mode `json`) ; ses verdicts sont gardés
    dans les colonnes `reference_*` pour mesurer le bruit d'un run à l'autre.
    """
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
    holdout = pairs.filter(
        pl.col("libelle").map_elements(is_holdout, return_dtype=pl.Boolean)
    ).join(ref, on=KEY, how="inner")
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
        n = min(per_stratum, len(group))
        parts.append(
            group.sample(n=n, seed=seed).with_columns(
                pl.lit(len(group) / n if n else 0.0).alias("weight"),
                pl.lit(len(group)).alias("stratum_size"),
            )
        )
    return pl.concat(parts)


async def run_variants(
    sample: pl.DataFrame,
    verifiers: dict[str, MatchVerifier],
    run_dir: str,
    concurrency: int,
    resume: bool,
    seed: int,
) -> None:
    """Fait passer chaque variante sur chaque paire, appels entrelacés."""
    rows = sample.select(KEY).to_dicts()
    done: dict[str, set] = {}
    sinks = {}
    for variant in verifiers:
        path = checkpoint_path(run_dir, variant)
        done[variant] = set()
        if resume and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line)
                    done[variant].add(tuple(entry[k] for k in KEY))
        sinks[variant] = open(path, "a" if resume else "w", encoding="utf-8")

    jobs = [
        (variant, row)
        for variant in verifiers
        for row in rows
        if tuple(row[k] for k in KEY) not in done[variant]
    ]
    # Entrelacées : chaque variante voit la même charge de l'endpoint en moyenne.
    random.Random(seed).shuffle(jobs)
    total = len(jobs)
    logger.info(f"{total} appels à faire ({len(rows)} paires × {len(verifiers)} variantes)")
    semaphore = asyncio.Semaphore(concurrency)
    session_id = f"compare_verifier_variants-{os.path.basename(os.path.dirname(run_dir))}"
    counter = {"n": 0}

    async def handle(variant: str, row: dict) -> None:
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
            "second_pass": verification.second_pass,
            "attempt_count": verification.attempt_count,
            "duration_s": duration,
        }
        sinks[variant].write(json.dumps(entry, ensure_ascii=False) + "\n")
        sinks[variant].flush()
        logger.info(
            f"{counter['n']}/{total} [{variant}] {duration:5.1f}s {code} -> "
            f"{'ok' if verification.is_match else 'rejet'} "
            f"(alt {verification.alternative_code}, outils {verification.tool_call_count})"
        )

    try:
        await asyncio.gather(*(handle(v, r) for v, r in jobs))
    finally:
        for sink in sinks.values():
            sink.close()


def collect(run_dir: str, sample: pl.DataFrame, variants: list[str]) -> pl.DataFrame:
    """Une ligne par (paire, variante), référence comprise, avec strate et poids."""
    base = sample.select(*KEY, "expected_match", "stratum", "weight")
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
                "tool_call_count",
                "second_pass",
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
    if "second_pass" in df.columns and df["second_pass"].drop_nulls().len():
        out["second_pass_rate"] = df["second_pass"].drop_nulls().mean()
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


def summarize(df: pl.DataFrame, variants: list[str]) -> dict:
    order = [REFERENCE, *variants]
    summary = {"variants": {}, "changes": {}}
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
    for variant in variants:
        if variant != "json" and variant in summary["variants"]:
            summary["changes"][f"{variant}_vs_json"] = paired_changes(df, variant, "json")
    if "json" in summary["variants"]:
        summary["changes"]["json_vs_reference"] = paired_changes(df, "json", REFERENCE)
    return summary


def _pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}%"


def _sec(x) -> str:
    return "—" if x is None or x != x else f"{x:.1f} s"


def render_report(summary: dict, sample: pl.DataFrame, run_dir: str) -> str:
    sizes = (
        sample.group_by("stratum")
        .agg(pl.len().alias("n"), pl.col("stratum_size").first())
        .sort("stratum")
    )
    lines = [
        "# MatchVerifier : rendu en JSON, verdict par outil, second passage (NAF 2008)",
        "",
        f"Run : `{run_dir}`. Paires mises de côté (`conventions_naf2008.is_holdout`), "
        "tirage stratifié sur le run de référence. Vérité exacte (même sous-classe). "
        "Méthode : cf. `src.evaluation.compare_verifier_variants`.",
        "",
        "| Strate | Paires tirées | Taille dans la partie mise de côté |",
        "|---|---|---|",
        *[f"| {r['stratum']} | {r['n']} | {r['stratum_size']} |" for r in sizes.to_dicts()],
        "",
        "## Résultats pondérés (ramenés à la partie mise de côté)",
        "",
        "| Variante | Rappel des erreurs | Rejets à tort | Alternative = humain "
        "(erreurs détectées) | Durée moyenne | Durée p90 | Appelle get_notices | Second passage |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for variant, m in summary["variants"].items():
        w = m["weighted"]
        lines.append(
            f"| {variant} | {_pct(w['error_recall'])} | {_pct(w['false_rejection_rate'])} | "
            f"{_pct(w['alternative_recovers_expected'])} | {_sec(w['duration_mean_s'])} | "
            f"{_sec(w['duration_p90_s'])} | {_pct(w.get('notice_read_rate'))} | "
            f"{_pct(w.get('second_pass_rate'))} |"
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
        "`json_vs_reference` mesure le bruit d'un run à l'autre à prompt égal.",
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
    lines += [
        "",
        "_Version agrégée, sans aucun libellé (données soumises au secret statistique)._",
        "",
    ]
    return "\n".join(lines)


def report(run_dir: str, variants: list[str]) -> None:
    sample = pl.read_parquet(os.path.join(run_dir, SAMPLE_FILENAME))
    df = collect(run_dir, sample, variants)
    df.write_parquet(os.path.join(run_dir, RESULTS_FILENAME))
    summary = summarize(df, variants)
    with open(os.path.join(run_dir, SUMMARY_FILENAME), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    text = render_report(summary, sample, run_dir)
    with open(os.path.join(run_dir, REPORT_FILENAME), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="tirer l'échantillon et faire passer les variantes")
    run_p.add_argument("--pairs", default=DEFAULT_PAIRS)
    run_p.add_argument("--reference", default=DEFAULT_RESULTS)
    run_p.add_argument("--output", default=DEFAULT_OUTPUT)
    run_p.add_argument("--n-samples", type=int, default=300)
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument("--variants", default=",".join(VERIFIER_MODES))
    run_p.add_argument("--concurrency", type=int, default=8)
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument(
        "--allow-dirty",
        action="store_true",
        help="lancer malgré des modifications non commitées du prompt (dossier -dirty)",
    )

    rep_p = sub.add_parser("report", help="agréger les checkpoints d'un run")
    rep_p.add_argument("--run-dir", required=True)
    rep_p.add_argument("--variants", default=",".join(VERIFIER_MODES))

    args = parser.parse_args()
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown = set(variants) - set(VERIFIER_MODES)
    if unknown:
        parser.error(f"variantes inconnues : {sorted(unknown)}")

    if args.command == "report":
        report(args.run_dir, variants)
        return

    assert_clean(
        PROMPT_FILES + ["src/evaluation/compare_verifier_variants.py"],
        allow_dirty=args.allow_dirty,
    )
    run_dir = os.path.join(args.output, run_subpath(allow_dirty=args.allow_dirty))
    os.makedirs(run_dir, exist_ok=True)
    graph = Graph(neo4j_config)

    sample_path = os.path.join(run_dir, SAMPLE_FILENAME)
    if args.resume and os.path.exists(sample_path):
        sample = pl.read_parquet(sample_path)
    else:
        pairs, _ = prepare_expected_pairs(
            pl.read_parquet(args.pairs), graph, "libelle", "apet_finale", "apet_manual"
        )
        sample = build_sample(pairs, pl.read_parquet(args.reference), args.n_samples, args.seed)
        sample.write_parquet(sample_path)
    logger.info(
        f"Échantillon : {len(sample)} paires ("
        + ", ".join(f"{s} {int((sample['stratum'] == s).sum())}" for s in STRATA)
        + f") -> {run_dir}"
    )

    verifiers = {v: MatchVerifier(graph, mode=v) for v in variants}
    asyncio.run(run_variants(sample, verifiers, run_dir, args.concurrency, args.resume, args.seed))
    report(run_dir, variants)


if __name__ == "__main__":
    main()
