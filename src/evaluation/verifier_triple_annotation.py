"""Juger les variantes du MatchVerifier contre une annotation multiple du code NAF 2008.

Lors de la campagne de triple annotation NAF 2025 (déc. 2024 - janv. 2025, 600 tâches,
3 annotateurs), chaque annotateur a aussi répondu à « NAF2008_OK » : le code NAF 2008
attribué en production (`apet_finale`, règle AUTO ou modèle FASTTEXT) est-il bon ?
C'est la question que pose le MatchVerifier, posée ici deux ou trois fois par libellé,
indépendamment. Cela donne une vérité terrain plus robuste qu'une recodification
unique, et surtout une mesure du **désaccord** humain :

- `unanime_ok` : tous les annotateurs valident le code ;
- `unanime_faux` : tous le rejettent ;
- `litigieux` : ils ne sont pas d'accord. Le cas est discutable : on n'y attend pas un
  verdict « juste », mais un modèle qui hésite (p_match intermédiaire, score serré)
  plutôt qu'un verdict tranché, et qui suit la part d'annotateurs qui valident.

Mesures, pondérées par strate quand `unanime_ok` est sous-échantillonné :

- accord avec la majorité (hors égalité 1-1) ; rappel des codes unanimement faux ;
  rejets de codes unanimement bons ;
- le modèle vu comme un annotateur de plus : accord moyen modèle-annotateur, à côté de
  l'accord moyen entre deux annotateurs sur les mêmes tâches ;
- sur les cas litigieux : part acceptée et p_match moyen selon la part de « Oui »,
  et écart entre score du code et score de l'alternative (serré ou non) ;
- calibration : score de Brier de p_match contre la part de « Oui » (étiquette douce) ;
- par rapport à `json` : verdicts corrigés / cassés (vs majorité), par strate.

Les variantes sont celles de src.evaluation.compare_verifier_variants (mêmes
réglages, même partage d'appels à prompt identique). Les libellés sont soumis au
secret statistique : tout reste sous data/eval/verifier_triple_annotation_naf2008/
(ignoré par git) sauf report.md, agrégé. Aucun nom d'annotateur n'est gardé
(identifiants remplacés par A, B, C).

Usage :
    NOMENCLATURE=naf2008 uv run -m src.evaluation.verifier_triple_annotation run \
        --variants json,second_pass,passage_full --n-unanimous-ok 200
    NOMENCLATURE=naf2008 uv run -m src.evaluation.verifier_triple_annotation report \
        --run-dir data/eval/verifier_triple_annotation_naf2008/<commit>/<modèle> --variants ...
"""

import argparse
import asyncio
import glob
import json
import logging
import os
import subprocess

import polars as pl

from src.agents.closers.match_verifier import MatchVerifier
from src.config import neo4j_config
from src.evaluation.compare_verifier_variants import (
    KEY,
    VARIANTS,
    checkpoint_path,
    expand_variants,
    run_variants,
)
from src.evaluation.conventions_naf2008 import is_holdout
from src.evaluation.match_verifier_eval import PROMPT_FILES
from src.evaluation.metrics import normalize_code
from src.guidelines.index import DEFAULT_FICHES, GuidelineConfig, GuidelineIndex, GuidelineProvider
from src.neo4j_graph.graph import Graph
from src.utils.logging import configure_logging
from src.utils.run_provenance import assert_clean, run_subpath

configure_logging()
logger = logging.getLogger(__name__)

DEFAULT_SOURCE = (
    "s3://projet-ape/label-studio/annotation-campaign-2024/rev-NAF2025/eval-annotation/"
    "triple-annotation/data-annotated/in-progress/batch-1/"
)
DEFAULT_CACHE = "data/eval/triple_annotation_naf2008/exports"
DEFAULT_OUTPUT = "data/eval/verifier_triple_annotation_naf2008"
SAMPLE_FILENAME = "sample.parquet"
RESULTS_FILENAME = "results.parquet"
SUMMARY_FILENAME = "summary.json"
REPORT_FILENAME = "report.md"
STRATA = ("unanime_ok", "unanime_faux", "litigieux")
OK_FIELD = "NAF2008_OK"
DEFAULT_VARIANTS = "json,second_pass,passage_full"
TIGHT_GAP = 20


def fetch_exports(source: str, cache: str) -> str:
    """Copie locale des exports Label Studio (un JSON par annotation)."""
    if not source.startswith("s3://"):
        return source
    os.makedirs(cache, exist_ok=True)
    endpoint = os.environ.get("AWS_S3_ENDPOINT")
    cmd = ["aws", "s3", "sync", source, cache, "--only-show-errors"]
    if endpoint:
        cmd += ["--endpoint-url", f"https://{endpoint}"]
    subprocess.run(cmd, check=True)
    return cache


def read_annotations(export_dir: str) -> pl.DataFrame:
    """Une ligne par (tâche, annotateur) : verdict sur le code 2008 et code 2025 choisi.

    Un annotateur qui a soumis deux fois la même tâche compte une fois (dernière
    annotation). Les annotations sans réponse à NAF2008_OK sont écartées.
    """
    rows = []
    for path in sorted(glob.glob(os.path.join(export_dir, "*"))):
        if os.path.isdir(path):
            continue
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        ok, naf2025 = None, None
        for r in d.get("result", []):
            choices = r.get("value", {}).get("choices")
            if not choices:
                continue
            if r.get("from_name") == OK_FIELD:
                ok = choices[0]
            elif naf2025 is None:
                naf2025 = choices[0]
        data = d["task"]["data"]
        rows.append(
            {
                "annotation_id": d["id"],
                "task": d["task"]["id"],
                "annotator_id": d["completed_by"]["id"],
                "ok": {"Oui": True, "Non": False}.get(ok),
                "naf2025": naf2025,
                "libelle": data.get("libelle"),
                "apet_finale": data.get("apet_finale"),
                "mode_calcul_apet": data.get("mode_calcul_apet"),
            }
        )
    df = pl.DataFrame(rows).filter(pl.col("ok").is_not_null())
    letters = {a: chr(ord("A") + i) for i, a in enumerate(sorted(df["annotator_id"].unique()))}
    return (
        df.sort("annotation_id")
        .unique(["task", "annotator_id"], keep="last", maintain_order=True)
        .with_columns(pl.col("annotator_id").replace_strict(letters).alias("annotator"))
        .drop("annotator_id")
    )


def build_tasks(annotations: pl.DataFrame, graph: Graph | None = None) -> pl.DataFrame:
    """Une ligne par tâche : verdicts humains, strate, majorité.

    Les annotations restent par tâche (2 ou 3 annotateurs distincts) : plusieurs tâches
    au même libellé et au même code gardent chacune les leurs, et partagent un seul
    appel au vérificateur (clé KEY). Les codes inconnus du graphe sont écartés (le
    vérificateur n'aurait pas de notice).
    """
    tasks = (
        annotations.with_columns(
            pl.col("apet_finale").map_elements(normalize_code, return_dtype=pl.Utf8)
        )
        .group_by("task", maintain_order=True)
        .agg(
            pl.col("libelle").first(),
            pl.col("apet_finale").first().alias("current_code"),
            pl.col("mode_calcul_apet").first(),
            pl.col("annotator"),
            pl.col("ok").alias("human_verdicts"),
            pl.col("naf2025").alias("naf2025_annotations"),
        )
        .with_columns(
            pl.col("human_verdicts").list.len().alias("n_annotations"),
            pl.col("human_verdicts").list.sum().alias("n_ok"),
        )
        .with_columns(
            (pl.col("n_ok") / pl.col("n_annotations")).alias("share_ok"),
            pl.when(pl.col("n_ok") == pl.col("n_annotations"))
            .then(pl.lit("unanime_ok"))
            .when(pl.col("n_ok") == 0)
            .then(pl.lit("unanime_faux"))
            .otherwise(pl.lit("litigieux"))
            .alias("stratum"),
            pl.when(2 * pl.col("n_ok") > pl.col("n_annotations"))
            .then(True)
            .when(2 * pl.col("n_ok") < pl.col("n_annotations"))
            .then(False)
            .otherwise(None)
            .alias("expected_match"),
            # Colonne de clé partagée avec compare_verifier_variants : pas de code
            # humain NAF 2008 ici.
            pl.lit("").alias("expected_code"),
        )
    )
    tasks = tasks.filter(pl.col("n_annotations") >= 2)
    if graph is not None:
        known = {c: bool(graph.get_code_information(c)) for c in tasks["current_code"].unique()}
        tasks = tasks.filter(pl.col("current_code").replace_strict(known, return_dtype=pl.Boolean))
    return tasks.with_columns(
        pl.col("libelle")
        .map_elements(is_holdout, return_dtype=pl.Boolean)
        .alias("conventions_holdout")
    )


def build_sample(tasks: pl.DataFrame, n_unanimous_ok: int | None, seed: int) -> pl.DataFrame:
    """Toutes les tâches litigieuses et unanimement fausses ; `n_unanimous_ok` tâches
    unanimement bonnes tirées au hasard (toutes si None). Poids = taille / tirage."""
    parts = []
    for stratum in STRATA:
        part = tasks.filter(pl.col("stratum") == stratum)
        size = len(part)
        if stratum == "unanime_ok" and n_unanimous_ok is not None and n_unanimous_ok < size:
            part = part.sample(n_unanimous_ok, seed=seed, shuffle=True)
        parts.append(
            part.with_columns(
                pl.lit(size).alias("stratum_size"),
                pl.lit(size / max(len(part), 1)).alias("weight"),
            )
        )
    return pl.concat(parts)


def collect(run_dir: str, sample: pl.DataFrame, variants: list[str]) -> pl.DataFrame:
    base = sample.select(
        *KEY,
        "stratum",
        "weight",
        "expected_match",
        "share_ok",
        "n_ok",
        "n_annotations",
        "human_verdicts",
        "mode_calcul_apet",
    )
    frames = []
    for variant in variants:
        path = checkpoint_path(run_dir, variant)
        if not os.path.exists(path):
            continue
        df = pl.read_ndjson(path, infer_schema_length=None)
        keep = [
            c
            for c in (
                "verdict",
                "match_score",
                "alternative_code",
                "alternative_score",
                "p_match",
                "duration_s",
                "explanation",
                "guideline_fiches",
                "guideline_score",
                "shared_from",
            )
            if c in df.columns
        ]
        frames.append(df.select(*KEY, pl.lit(variant).alias("variant"), *keep))
    if not frames:
        raise SystemExit(f"aucun checkpoint dans {run_dir}")
    return pl.concat(frames, how="diagonal_relaxed").join(base, on=KEY, how="inner")


def _wmean(df: pl.DataFrame, expr: pl.Expr) -> float | None:
    d = df.select(expr.alias("x"), "weight").drop_nulls("x")
    if not len(d) or d["weight"].sum() == 0:
        return None
    return float((d["x"].cast(pl.Float64) * d["weight"]).sum() / d["weight"].sum())


def _pairwise_human_agreement(verdicts: list[bool]) -> float:
    n = len(verdicts)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return sum(verdicts[i] == verdicts[j] for i, j in pairs) / len(pairs)


def variant_metrics(df: pl.DataFrame) -> dict:
    """Métriques d'une variante (une ligne par tâche), pondérées par strate."""
    df = df.filter(pl.col("verdict").is_not_null()).with_columns(
        pl.struct("human_verdicts", "verdict")
        .map_elements(
            lambda r: (
                sum(h == r["verdict"] for h in r["human_verdicts"]) / len(r["human_verdicts"])
            ),
            return_dtype=pl.Float64,
        )
        .alias("model_human_agreement"),
        pl.col("human_verdicts")
        .map_elements(_pairwise_human_agreement, return_dtype=pl.Float64)
        .alias("human_human_agreement"),
        (pl.col("match_score") - pl.col("alternative_score")).abs().alias("gap"),
    )
    out = {
        "n": len(df),
        "majority_agreement": _wmean(
            df.filter(pl.col("expected_match").is_not_null()),
            pl.col("verdict") == pl.col("expected_match"),
        ),
        "model_human_agreement": _wmean(df, pl.col("model_human_agreement")),
        "human_human_agreement": _wmean(df, pl.col("human_human_agreement")),
        "brier_soft": _wmean(
            df.filter(pl.col("p_match").is_not_null()),
            (pl.col("p_match") - pl.col("share_ok")) ** 2,
        ),
        "mean_duration_s": float(df["duration_s"].mean()) if len(df) else None,
        "by_stratum": {},
    }
    for stratum in STRATA:
        s = df.filter(pl.col("stratum") == stratum)
        if not len(s):
            continue
        out["by_stratum"][stratum] = {
            "n": len(s),
            "accept_rate": float(s["verdict"].mean()),
            "mean_p_match": float(s["p_match"].mean())
            if s["p_match"].is_not_null().any()
            else None,
            "tight_rate": float((s["gap"] < TIGHT_GAP).mean())
            if s["gap"].is_not_null().any()
            else None,
            "model_human_agreement": float(s["model_human_agreement"].mean()),
        }
    lit = df.filter(pl.col("stratum") == "litigieux")
    out["litigious_by_share"] = [
        {
            "share_ok": float(share),
            "n": len(g),
            "accept_rate": float(g["verdict"].mean()),
            "mean_p_match": float(g["p_match"].mean())
            if g["p_match"].is_not_null().any()
            else None,
            "tight_rate": float((g["gap"] < TIGHT_GAP).mean())
            if g["gap"].is_not_null().any()
            else None,
        }
        for (share,), g in sorted(lit.group_by("share_ok"), key=lambda t: t[0][0])
    ]
    if "guideline_fiches" in df.columns:
        out["guideline_shown_rate"] = _wmean(df, pl.col("guideline_fiches").is_not_null())
    if "shared_from" in df.columns:
        out["shared_rate"] = float(df["shared_from"].is_not_null().mean())
    return out


def changes_against(df: pl.DataFrame, variant: str, against: str) -> dict:
    """Verdicts qui changent entre deux variantes ; corrigés / cassés vs la majorité,
    et, sur les litigieux, déplacements vers la part majoritaire de « Oui »."""
    a = df.filter(pl.col("variant") == variant).select(*KEY, pl.col("verdict").alias("v"))
    b = df.filter(pl.col("variant") == against).select(
        *KEY, pl.col("verdict").alias("w"), "stratum", "expected_match"
    )
    j = a.join(b, on=KEY, how="inner").drop_nulls(["v", "w"])
    changed = j.filter(pl.col("v") != pl.col("w"))
    decided = changed.filter(pl.col("expected_match").is_not_null())
    out = {
        "n": len(j),
        "changed": len(changed),
        "fixed": int((decided["v"] == decided["expected_match"]).sum()),
        "broken": int((decided["w"] == decided["expected_match"]).sum()),
        "by_stratum": {},
    }
    for stratum in STRATA:
        s = changed.filter(pl.col("stratum") == stratum)
        d = s.filter(pl.col("expected_match").is_not_null())
        out["by_stratum"][stratum] = {
            "changed": len(s),
            "fixed": int((d["v"] == d["expected_match"]).sum()),
            "broken": int((d["w"] == d["expected_match"]).sum()),
        }
    return out


def summarize(df: pl.DataFrame, variants: list[str], sample: pl.DataFrame) -> dict:
    summary = {
        "sample": {
            "n": len(sample),
            "by_stratum": {
                s: {
                    "drawn": int((sample["stratum"] == s).sum()),
                    "population": int(
                        sample.filter(pl.col("stratum") == s)["stratum_size"].first() or 0
                    ),
                }
                for s in STRATA
            },
            "conventions_holdout_rate": float(sample["conventions_holdout"].mean()),
            "by_mode_calcul": dict(sample["mode_calcul_apet"].value_counts().iter_rows()),
        },
        "variants": {},
        "changes": {},
    }
    # Run partiel (arrêté, appels abandonnés) : les métriques par variante portent sur
    # les tâches jugées par toutes, pour rester comparables d'une ligne à l'autre.
    present = [v for v in variants if (df["variant"] == v).any()]
    judged = df.filter(pl.col("verdict").is_not_null())
    common = (
        judged.group_by(KEY)
        .agg(pl.col("variant").n_unique().alias("n_variants"))
        .filter(pl.col("n_variants") == len(present))
        .select(KEY)
    )
    df_common = df.join(common, on=KEY, how="semi")
    summary["sample"]["n_common_tasks"] = (
        int(df_common.filter(pl.col("variant") == present[0]).height) if present else 0
    )
    for variant in variants:
        part = df_common.filter(pl.col("variant") == variant)
        if len(part):
            summary["variants"][variant] = variant_metrics(part)
            summary["variants"][variant]["by_mode_calcul"] = {
                mode: variant_metrics(g)["majority_agreement"]
                for (mode,), g in part.group_by("mode_calcul_apet")
            }
    if "json" in summary["variants"]:
        for variant in summary["variants"]:
            if variant != "json":
                summary["changes"][variant] = changes_against(df, variant, "json")
    return summary


def _pct(x) -> str:
    return "—" if x is None else f"{100 * x:.1f} %"


def _num(x, fmt=".3f") -> str:
    return "—" if x is None else format(x, fmt)


def render_report(summary: dict) -> str:
    s = summary["sample"]
    lines = [
        "# MatchVerifier contre la triple annotation du code NAF 2008",
        "",
        "Vérité terrain : réponses des annotateurs à « le code NAF 2008 de production est-il "
        "bon ? » (campagne de triple annotation NAF 2025, 2 ou 3 annotateurs par libellé).",
        "",
        "| Strate | Tirées | Population |",
        "|---|---|---|",
        *(f"| {k} | {v['drawn']} | {v['population']} |" for k, v in s["by_stratum"].items()),
        "",
        f"Part de libellés dans la partie mise de côté des conventions : "
        f"{_pct(s['conventions_holdout_rate'])}. Mode de calcul du code jugé : "
        + ", ".join(f"{k} {v}" for k, v in s["by_mode_calcul"].items())
        + ".",
        "",
        f"Tâches jugées par toutes les variantes (base des tableaux ci-dessous, hors "
        f"comparaison à `json`) : {s.get('n_common_tasks', '—')} sur {s['n']}.",
        "",
        "## Vue d'ensemble (pondérée)",
        "",
        "Accord modèle-annotateur : part moyenne d'annotateurs d'accord avec le modèle. "
        "Accord annotateur-annotateur : part moyenne de paires d'annotateurs d'accord, sur "
        "les mêmes tâches (le plafond humain). Brier : (p_match − part de « Oui »)².",
        "",
        "| Variante | Accord majorité | Accord modèle-annotateur | Accord entre annotateurs "
        "| Brier (souple) | Fiche montrée | Durée moyenne |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in summary["variants"].items():
        lines.append(
            f"| {name} | {_pct(m['majority_agreement'])} | {_pct(m['model_human_agreement'])} | "
            f"{_pct(m['human_human_agreement'])} | {_num(m['brier_soft'])} | "
            f"{_pct(m.get('guideline_shown_rate'))} | {_num(m['mean_duration_s'], '.1f')} s |"
        )
    lines += [
        "",
        "## Par strate",
        "",
        "Unanime ok : on veut accepter. Unanime faux : on veut rejeter. Litigieux : on veut "
        f"un modèle qui hésite (p_match intermédiaire, écart de scores < {TIGHT_GAP} points).",
        "",
        "| Variante | Strate | Paires | Acceptées | p_match moyen | Verdict serré | Accord modèle-annotateur |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in summary["variants"].items():
        for stratum, b in m["by_stratum"].items():
            lines.append(
                f"| {name} | {stratum} | {b['n']} | {_pct(b['accept_rate'])} | "
                f"{_num(b['mean_p_match'], '.2f')} | {_pct(b['tight_rate'])} | "
                f"{_pct(b['model_human_agreement'])} |"
            )
    lines += [
        "",
        "## Cas litigieux, selon la part d'annotateurs qui valident le code",
        "",
        "| Variante | Part de « Oui » | Paires | Acceptées | p_match moyen | Verdict serré |",
        "|---|---|---|---|---|---|",
    ]
    for name, m in summary["variants"].items():
        for r in m["litigious_by_share"]:
            lines.append(
                f"| {name} | {r['share_ok']:.2f} | {r['n']} | {_pct(r['accept_rate'])} | "
                f"{_num(r['mean_p_match'], '.2f')} | {_pct(r['tight_rate'])} |"
            )
    lines += [
        "",
        "## Accord avec la majorité selon le mode de calcul du code jugé",
        "",
        "| Variante | "
        + " | ".join(sorted({k for m in summary["variants"].values() for k in m["by_mode_calcul"]}))
        + " |",
    ]
    modes = sorted({k for m in summary["variants"].values() for k in m["by_mode_calcul"]})
    lines.append("|---|" + "---|" * len(modes))
    for name, m in summary["variants"].items():
        lines.append(
            f"| {name} | " + " | ".join(_pct(m["by_mode_calcul"].get(k)) for k in modes) + " |"
        )
    if summary["changes"]:
        lines += [
            "",
            "## Par rapport à `json` (paires, non pondéré)",
            "",
            "Corrigé : le nouveau verdict suit la majorité, l'ancien non ; cassé : l'inverse. "
            "Les égalités 1-1 changent sans être comptées.",
            "",
            "| Variante | Changés | Corrigés | Cassés | Unanime ok (c/+/−) | Unanime faux (c/+/−) | Litigieux (c/+/−) |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, c in summary["changes"].items():
            cells = [f"{b['changed']}/{b['fixed']}/{b['broken']}" for b in c["by_stratum"].values()]
            lines.append(
                f"| {name} | {c['changed']} | {c['fixed']} | {c['broken']} | "
                + " | ".join(cells)
                + " |"
            )
    lines += [
        "",
        "_Version agrégée, sans aucun libellé ni nom d'annotateur (données soumises au secret "
        "statistique)._",
        "",
    ]
    return "\n".join(lines)


def report(run_dir: str, variants: list[str]) -> None:
    sample = pl.read_parquet(os.path.join(run_dir, SAMPLE_FILENAME))
    df = collect(run_dir, sample, variants)
    df.write_parquet(os.path.join(run_dir, RESULTS_FILENAME))
    summary = summarize(df, variants, sample)
    with open(os.path.join(run_dir, SUMMARY_FILENAME), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(run_dir, REPORT_FILENAME), "w", encoding="utf-8") as f:
        f.write(render_report(summary))
    logger.info(f"Rapport : {os.path.join(run_dir, REPORT_FILENAME)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--source", default=DEFAULT_SOURCE)
    run_p.add_argument("--cache", default=DEFAULT_CACHE)
    run_p.add_argument("--output", default=DEFAULT_OUTPUT)
    run_p.add_argument("--variants", default=DEFAULT_VARIANTS)
    run_p.add_argument(
        "--n-unanimous-ok",
        type=int,
        default=None,
        help="tâches unanimement bonnes à tirer (toutes par défaut)",
    )
    run_p.add_argument("--limit", type=int, default=None, help="essai : n tâches au plus")
    run_p.add_argument("--seed", type=int, default=0)
    run_p.add_argument("--fiches", default=DEFAULT_FICHES)
    run_p.add_argument("--concurrency", type=int, default=8)
    run_p.add_argument("--resume", action="store_true")
    run_p.add_argument(
        "--run-dir",
        help="dossier du run (par défaut <output>/<commit>/<modèle>) : reprendre un run "
        "commencé à un autre commit",
    )
    run_p.add_argument("--allow-dirty", action="store_true")
    rep_p = sub.add_parser("report")
    rep_p.add_argument("--run-dir", required=True)
    rep_p.add_argument("--variants", default=DEFAULT_VARIANTS)
    args = parser.parse_args()
    try:
        variants = expand_variants(args.variants)
    except ValueError as e:
        parser.error(str(e))
    if args.command == "report":
        report(args.run_dir, variants)
        return

    assert_clean(
        PROMPT_FILES
        + [
            "src/evaluation/compare_verifier_variants.py",
            "src/evaluation/verifier_triple_annotation.py",
            "src/guidelines/index.py",
            "src/guidelines/fiches.py",
        ],
        allow_dirty=args.allow_dirty,
    )
    run_dir = args.run_dir or os.path.join(args.output, run_subpath(allow_dirty=args.allow_dirty))
    os.makedirs(run_dir, exist_ok=True)
    graph = Graph(neo4j_config)
    sample_path = os.path.join(run_dir, SAMPLE_FILENAME)
    if args.resume and os.path.exists(sample_path):
        sample = pl.read_parquet(sample_path)
    else:
        annotations = read_annotations(fetch_exports(args.source, args.cache))
        tasks = build_tasks(annotations, graph)
        sample = build_sample(tasks, args.n_unanimous_ok, args.seed)
        if args.limit:
            sample = pl.concat(
                g.head(max(1, args.limit // len(STRATA))) for _, g in sample.group_by("stratum")
            )
        sample.write_parquet(sample_path)
    logger.info(
        f"Échantillon : {len(sample)} tâches ("
        + ", ".join(f"{s} {int((sample['stratum'] == s).sum())}" for s in STRATA)
        + f") -> {run_dir}"
    )

    base_provider = None
    if any(VARIANTS[v].guideline for v in variants):
        base_provider = GuidelineProvider(GuidelineIndex.load(args.fiches), GuidelineConfig())
        base_provider.prefetch(sample["libelle"].to_list())
    verifiers = {}
    for variant in variants:
        spec = VARIANTS[variant]
        provider = base_provider.with_config(**spec.guideline.__dict__) if spec.guideline else None
        verifiers[variant] = MatchVerifier(
            graph, mode=spec.mode, guidelines=provider, **spec.verifier_kwargs()
        )
        verifiers[variant].replicate = spec.replicate
    asyncio.run(
        run_variants(
            sample.select(*KEY).unique(maintain_order=True),
            verifiers,
            run_dir,
            args.concurrency,
            args.resume,
            args.seed,
        )
    )
    report(run_dir, variants)


if __name__ == "__main__":
    main()
