"""Jeu d'évaluation NAF 2008 du MatchVerifier : code de production vs code humain.

Le test de la campagne d'annotation 2024 (`test_data_NAF2008.parquet`) porte le code
qu'un annotateur a retenu (`apet_manual`), mais pas celui que la chaîne de production
avait attribué. Celui-ci est dans les exports Label Studio de la même campagne
(`task.data.apet_finale`, un JSON par annotation), joints ici par `liasse_numero`.

On obtient l'exact analogue du protocole COICOP (cf. docs/eval/match_verifier_coicop.md) :
le code de production — `AUTO` (règles) ou `FASTTEXT` (modèle), cf. `mode_calcul_ape` —
joue le rôle de Sirus, l'annotateur celui de la vérité. Le parquet de sortie se donne
tel quel à src.evaluation.match_verifier_eval :

    NOMENCLATURE=naf2008 uv run -m src.evaluation.match_verifier_eval \
        --train-set data/eval/naf2008/pairs_test_NAF2008.parquet \
        --text-column libelle --code-column apet_finale \
        --expected-code-column apet_manual ...

`--rest` : le reste de la campagne, c'est-à-dire les liasses annotées hors du test. Le
code humain est lu dans l'annotation elle-même (`result`, taxonomie), le libellé dans
`task.data.libelle_activite_apet` (celui du test, à une exception près sur 269). Les
annotations annulées ou sans code sont écartées, comme les liasses dont les annotations
divergent. Attention : ce n'est pas un tirage au hasard comme le test (lots ciblés,
taux d'erreur de la production plus haut, une partie dans `in-progress`) ; la colonne
`statut` (`completed` / `in-progress`) et `lot` le permettent de le ventiler.

Usage :
    uv run -m src.evaluation.prepare_naf2008_pairs \
        --output data/eval/naf2008/pairs_test_NAF2008.parquet
    uv run -m src.evaluation.prepare_naf2008_pairs --rest \
        --output data/eval/naf2008/pairs_rest_NAF2008.parquet
"""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import polars as pl
from dotenv import load_dotenv

from src.evaluation.build_eval_set import load_dataframe
from src.utils.logging import configure_logging
from src.utils.storage import get_file_system

load_dotenv(override=True)
configure_logging()
logger = logging.getLogger(__name__)

CAMPAIGN = "projet-ape/label-studio/annotation-campaign-2024/NAF2008"
TEST_PATH = f"{CAMPAIGN}/preprocessed/test_data_NAF2008.parquet"
EXPORTS_PATH = f"{CAMPAIGN}/data-annotated"


def load_production_codes(exports_path: str) -> pl.DataFrame:
    """(liasse_numero, apet_finale) de chaque tâche annotée, terminée ou en cours."""
    fs = get_file_system()
    paths = [p for p in fs.find(exports_path) if not p.endswith(".keep")]
    logger.info(f"Reading {len(paths)} Label Studio exports under {exports_path}")

    def read(path: str) -> dict | None:
        try:
            data = json.loads(fs.cat(path))["task"]["data"]
        except (KeyError, TypeError, json.JSONDecodeError):
            return None
        return {"liasse_numero": data.get("liasse_numero"), "apet_finale": data.get("apet_finale")}

    with ThreadPoolExecutor(max_workers=32) as pool:
        rows = [r for r in pool.map(read, paths) if r and r["liasse_numero"]]
    codes = pl.DataFrame(rows).unique()
    conflicts = codes.group_by("liasse_numero").len().filter(pl.col("len") > 1)
    if len(conflicts):
        raise ValueError(f"{len(conflicts)} liasses ont plusieurs codes de production")
    return codes


def load_annotations(exports_path: str) -> pl.DataFrame:
    """Une ligne par liasse annotée : libellé, code de production, code humain (sans
    point), mode de calcul, statut et lot de l'export. Écarte les annotations annulées
    ou sans code, puis les liasses aux codes humains divergents."""
    fs = get_file_system()
    paths = [p for p in fs.find(exports_path) if not p.endswith(".keep")]
    logger.info(f"Reading {len(paths)} Label Studio exports under {exports_path}")

    def read(path: str) -> dict | None:
        try:
            export = json.loads(fs.cat(path))
            data = export["task"]["data"]
        except (KeyError, TypeError, json.JSONDecodeError):
            return None
        if export.get("was_cancelled"):
            return None
        paths_ = [
            r["value"].get("taxonomy")
            for r in export.get("result", [])
            if r.get("type") == "taxonomy"
        ]
        code = paths_[0][0][-1] if paths_ and paths_[0] and paths_[0][0] else None
        return {
            "liasse_numero": data.get("liasse_numero"),
            "libelle": data.get("libelle_activite_apet"),
            "apet_finale": data.get("apet_finale"),
            "apet_manual": code.replace(".", "") if code else None,
            "mode_calcul_ape": data.get("mode_calcul_ape"),
            "statut": path.split("/")[-3],
            "lot": path.split("/")[-2],
        }

    with ThreadPoolExecutor(max_workers=32) as pool:
        rows = [r for r in pool.map(read, paths) if r and r["liasse_numero"]]
    df = pl.DataFrame(rows, infer_schema_length=None).drop_nulls(
        ["libelle", "apet_finale", "apet_manual"]
    )
    # une liasse peut figurer dans plusieurs exports (instantanés successifs)
    by_liasse = df.group_by("liasse_numero").agg(
        pl.col("apet_manual").n_unique().alias("n_codes"),
        pl.all().exclude("apet_manual").sort_by("statut").first(),
        pl.col("apet_manual").first(),
    )
    divergent = by_liasse.filter(pl.col("n_codes") > 1)
    if len(divergent):
        logger.warning(f"{len(divergent)} liasses aux codes humains divergents, écartées")
    return by_liasse.filter(pl.col("n_codes") == 1).drop("n_codes")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-set", default=TEST_PATH)
    parser.add_argument("--exports", default=EXPORTS_PATH)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--rest", action="store_true", help="les liasses annotées hors du test (cf. docstring)"
    )
    args = parser.parse_args()

    test = load_dataframe(args.test_set)
    if args.rest:
        # hors du test par liasse, et par libellé : un libellé du test ne doit pas
        # revenir ici, pour que ce jeu reste indépendant des réglages faits sur le test
        pairs = (
            load_annotations(args.exports)
            .join(test.select("liasse_numero"), on="liasse_numero", how="anti")
            .join(
                test.select(pl.col("text_description").alias("libelle")).unique(),
                on="libelle",
                how="anti",
            )
        )
        logger.info(
            f"{len(pairs)} liasses hors du test ; accord production / humain : "
            f"{(pairs['apet_finale'] == pairs['apet_manual']).mean():.1%}"
        )
        _write(pairs, args.output)
        return 0
    codes = load_production_codes(args.exports)
    pairs = (
        test.join(codes, on="liasse_numero", how="left")
        .rename({"text_description": "libelle"})
        .with_columns(pl.col("apet_manual").replace("", None))
    )
    missing = pairs.filter(pl.col("apet_finale").is_null())
    if len(missing):
        logger.warning(f"{len(missing)} lignes sans code de production, écartées")
    pairs = pairs.drop_nulls(["apet_finale", "apet_manual"])
    logger.info(
        f"{len(pairs)} lignes ; accord production / humain : "
        f"{(pairs['apet_finale'] == pairs['apet_manual']).mean():.1%}"
    )
    _write(pairs, args.output)
    return 0


def _write(pairs: pl.DataFrame, output: str) -> None:
    with (
        get_file_system().open(output, "wb")
        if output.startswith("projet-")
        else open(output, "wb") as f
    ):
        pairs.write_parquet(f)
    logger.info(f"Écrit : {output}")


if __name__ == "__main__":
    raise SystemExit(main())
