"""Tests de l'extraction des conventions candidates (partie sans LLM).

Portent sur ce qui, faux, fausserait le rapport sans que rien ne le signale : le tirage
de la partie mise de côté, le type d'incohérence, l'asymétrie d'un couple et le statut
final qui corrige le diagnostic du LLM.
"""

import polars as pl

from src.evaluation.conventions_naf2008 import (
    HOLDOUT_SHARE,
    annotate,
    build_groups,
    coverage,
    hub_codes,
    is_holdout,
    status,
)


def test_holdout_is_deterministic_and_ignores_case_and_spacing():
    assert is_holdout("Location de  biens") == is_holdout("location de biens")
    share = sum(is_holdout(f"libellé {i}") for i in range(5000)) / 5000
    assert abs(share - HOLDOUT_SHARE) < 0.03


def _results(rows):
    return pl.DataFrame(
        rows,
        schema=[
            "libelle",
            "current_code",
            "expected_code",
            "match_verifier_verdict",
            "match_verifier_alternative_code",
        ],
        orient="row",
    ).with_columns(pl.lit("expl").alias("match_verifier_explanation"), pl.lit(1).alias("n_rows"))


def _pairs(results):
    return results.select(
        "libelle",
        pl.col("current_code").alias("apet_finale"),
        pl.col("expected_code").alias("apet_manual"),
        pl.lit("AUTO").alias("mode_calcul_ape"),
    )


def test_incoherence_types():
    res = _results(
        [
            ("a", "6820B", "6820B", False, "68.32A"),  # faux rejet
            ("b", "6832A", "6820B", True, "68.20A"),  # erreur manquée
            ("c", "6820A", "6820B", False, "68.32A"),  # alternative divergente
            ("d", "6820A", "6820B", False, "68.20B"),  # rejet à raison, cohérent
            ("e", "6820B", "6820B", True, "68.20A"),  # accord
        ]
    )
    df = annotate(res, _pairs(res), {"6820A", "6820B", "6832A"})
    assert df.sort("libelle")["incoherence"].to_list() == [
        "faux_rejet",
        "erreur_manquee",
        "alternative_divergente",
        None,
        None,
    ]
    assert df["lu"].to_list()[:2] == ["6832A", "6832A"]


def test_asymmetry_counts_the_reverse_direction():
    # Le libellé est tiré pour tomber en découverte (cf. is_holdout).
    libs = [f"lib {i}" for i in range(200) if not is_holdout(f"lib {i}")]
    rows = [(libs[i], "4791A", "4791A", False, "47.91B") for i in range(6)]
    rows += [(libs[6 + i], "4791B", "4791B", False, "47.91A") for i in range(2)]
    res = _results(rows)
    groups = build_groups(annotate(res, _pairs(res), {"4791A", "4791B"}), min_pairs=5)
    assert groups.height == 1
    g = groups.row(0, named=True)
    assert (g["hum"], g["lu"], g["n"], g["n_inverse"]) == ("4791A", "4791B", 6, 2)
    assert g["asymetrie"] == 6 / 8


def test_status_lets_data_guardrails_override_the_llm():
    hubs = {"6420Z"}
    assert status("convention", 1.0, "6832A", hubs) == "convention"
    assert status("convention", 0.6, "4791B", hubs) == "frontiere"
    assert status("convention", 1.0, "6420Z", hubs) == "desaccord"
    assert status("erreur_lecture_modele", 1.0, "6420Z", hubs) == "erreur_lecture_modele"


def test_hub_needs_three_distinct_human_codes():
    groups = pl.DataFrame(
        {
            "hum": ["6630Z", "7010Z", "6820B", "1085Z", "5610A"],
            "lu": ["6420Z", "6420Z", "6420Z", "5610C", "5610C"],
        }
    )
    assert hub_codes(groups) == {"6420Z"}


def test_coverage_only_counts_incoherent_examples():
    index = {"1": {"role": "incoherent"}, "2": {"role": "incoherent"}, "3": {"role": "concordant"}}
    assert coverage({"exemples": [1, 3]}, index) == 0.5
