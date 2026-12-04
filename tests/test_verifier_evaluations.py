"""Tests de la grille des fiches et de l'évaluation sur la triple annotation (sans LLM).

Portent sur ce qui, faux, fausserait les comparaisons sans que rien ne le signale :
seuils rejoués, verdicts humains agrégés par tâche, accords et changements comptés.
"""

import json
import os

os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:1")
os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("GENERATION_MODEL", "test-model")

import polars as pl  # noqa: E402
import pytest  # noqa: E402

from src.evaluation.compare_verifier_variants import (  # noqa: E402
    GROUPS,
    expand_variants,
    threshold_sweep,
)
from src.evaluation.verifier_triple_annotation import (  # noqa: E402
    _pairwise_human_agreement,
    build_sample,
    build_tasks,
    changes_against,
    read_annotations,
    variant_metrics,
)
from src.guidelines.fiches import split_passages  # noqa: E402


def test_expand_variants_groups_and_dedup():
    assert expand_variants("modes") == ["json", "tool_verdict", "second_pass", "json_rep"]
    fiches = expand_variants("fiches,json")
    assert fiches[0] == "json" and fiches.count("json") == 1
    assert fiches == GROUPS["fiches"]
    with pytest.raises(ValueError):
        expand_variants("json,inconnue")


def _sweep_frame():
    key = {"current_code": "0111Z"}
    rows = []
    # (libellé, code juste ?, verdict json, verdict fiche, score de la fiche)
    for name, ok, v_json, v_fiche, score in [
        ("a", False, True, False, 0.72),  # corrigé, fiche forte
        ("b", True, True, False, 0.62),  # cassé, fiche faible
        ("c", True, True, True, None),  # pas de fiche
    ]:
        for variant, verdict in (("json", v_json), ("passage_full", v_fiche)):
            rows.append(
                {
                    "libelle": name,
                    **key,
                    "expected_code": "0111Z" if ok else "0112Z",
                    "expected_match": ok,
                    "stratum": "juste" if ok else "erreur",
                    "variant": variant,
                    "verdict": verdict,
                    "alternative_code": "0112Z",
                    "duration_s": 1.0,
                    "weight": 1.0,
                    "guideline_score": score if variant == "passage_full" else None,
                }
            )
    return pl.DataFrame(rows)


def test_threshold_sweep_falls_back_to_json_below_threshold():
    sweep = {r["threshold"]: r for r in threshold_sweep(_sweep_frame(), "passage_full")}
    # À 0.60 : les deux fiches sont montrées, un corrigé, un cassé.
    assert (sweep[0.60]["fixed"], sweep[0.60]["broken"]) == (1, 1)
    assert sweep[0.60]["shown_rate"] == pytest.approx(2 / 3)
    # À 0.70 : la fiche faible n'est plus montrée, la paire « b » reprend le verdict json.
    assert (sweep[0.70]["fixed"], sweep[0.70]["broken"]) == (1, 0)
    # À 0.75 : plus aucune fiche, la variante redevient json.
    assert (sweep[0.75]["fixed"], sweep[0.75]["broken"]) == (0, 0)


def test_split_passages_overlap_and_cover_all_words():
    paragraphs = [" ".join(f"p{i}w{j}" for j in range(60)) for i in range(6)]
    passages = split_passages("\n\n".join(paragraphs), window=150)
    assert len(passages) > 1
    words = {w for p in passages for w in p.split()}
    assert words == {w for p in paragraphs for w in p.split()}
    # Recouvrement d'un paragraphe entre fenêtres voisines.
    assert set(passages[0].split()) & set(passages[1].split())


def _export(tmp_path, ann_id, task, annotator, ok, libelle="vente de pain", code="1071C"):
    d = {
        "id": ann_id,
        "result": [
            {"from_name": "NAF2008_OK", "value": {"choices": [ok]}},
            {"from_name": "Choisissez dans la liste", "value": {"choices": ["1071Y"]}},
            {"from_name": "rating", "value": {"rating": 1}},
        ],
        "completed_by": {"id": annotator, "first_name": "x", "last_name": "y", "email": "z"},
        "task": {
            "id": task,
            "data": {"libelle": libelle, "apet_finale": code, "mode_calcul_apet": "AUTO"},
        },
    }
    (tmp_path / str(ann_id)).write_text(json.dumps(d))


def test_annotations_aggregated_per_task_without_names(tmp_path):
    # Tâche 1 : 3 Oui ; tâche 2 : Oui/Non (égalité) ; tâche 3 : Non/Non/Oui ;
    # tâche 4 : même libellé et code que la 1, une seule annotation (écartée) ;
    # l'annotateur 7 resoumet la tâche 2 : seule sa dernière réponse compte.
    for i, (task, who, ok) in enumerate(
        [
            (1, 7, "Oui"),
            (1, 8, "Oui"),
            (1, 9, "Oui"),
            (2, 7, "Non"),
            (2, 8, "Non"),
            (2, 7, "Oui"),
            (3, 7, "Non"),
            (3, 8, "Non"),
            (3, 9, "Oui"),
            (4, 7, "Oui"),
        ]
    ):
        _export(tmp_path, 100 + i, task, who, ok, libelle=f"lib {task if task != 4 else 1}")
    ann = read_annotations(str(tmp_path))
    assert set(ann["annotator"]) == {"A", "B", "C"}
    assert not {"first_name", "last_name", "email", "annotator_id"} & set(ann.columns)
    tasks = {r["task"]: r for r in build_tasks(ann).iter_rows(named=True)}
    assert set(tasks) == {1, 2, 3}
    assert (tasks[1]["stratum"], tasks[1]["expected_match"]) == ("unanime_ok", True)
    assert (tasks[2]["stratum"], tasks[2]["expected_match"]) == ("litigieux", None)
    assert tasks[2]["n_annotations"] == 2
    assert (tasks[3]["stratum"], tasks[3]["expected_match"]) == ("litigieux", False)
    assert tasks[3]["share_ok"] == pytest.approx(1 / 3)
    assert tasks[1]["current_code"] == "1071C"


def test_build_sample_keeps_rare_strata_and_weights_unanimous_ok():
    tasks = pl.DataFrame(
        {
            "task": range(12),
            "stratum": ["unanime_ok"] * 9 + ["unanime_faux", "litigieux", "litigieux"],
        }
    )
    s = build_sample(tasks, n_unanimous_ok=3, seed=0)
    counts = dict(s.group_by("stratum").len().iter_rows())
    assert counts == {"unanime_ok": 3, "unanime_faux": 1, "litigieux": 2}
    w = dict(s.group_by("stratum").agg(pl.col("weight").first()).iter_rows())
    assert w["unanime_ok"] == 3.0 and w["litigieux"] == 1.0


def test_pairwise_human_agreement():
    assert _pairwise_human_agreement([True, True, True]) == 1.0
    assert _pairwise_human_agreement([True, False]) == 0.0
    assert _pairwise_human_agreement([True, True, False]) == pytest.approx(1 / 3)


def _triple_results():
    rows = []
    # (libellé, verdicts humains, verdict json, verdict fiche)
    for name, humans, v_json, v_fiche in [
        ("a", [True, True, True], True, True),
        ("b", [False, False, False], True, False),  # corrigé
        ("c", [True, True, False], True, False),  # cassé
        ("d", [True, False], True, False),  # égalité : changé, non compté
    ]:
        n_ok = sum(humans)
        stratum = (
            "unanime_ok" if n_ok == len(humans) else "unanime_faux" if n_ok == 0 else "litigieux"
        )
        expected = True if 2 * n_ok > len(humans) else False if 2 * n_ok < len(humans) else None
        for variant, verdict in (("json", v_json), ("passage_full", v_fiche)):
            rows.append(
                {
                    "libelle": name,
                    "current_code": "0111Z",
                    "expected_code": "",
                    "variant": variant,
                    "verdict": verdict,
                    "match_score": 80,
                    "alternative_score": 70,
                    "p_match": 0.9 if verdict else 0.1,
                    "duration_s": 1.0,
                    "stratum": stratum,
                    "weight": 1.0,
                    "expected_match": expected,
                    "share_ok": n_ok / len(humans),
                    "human_verdicts": humans,
                }
            )
    return pl.DataFrame(rows)


def test_changes_against_json_vs_majority():
    c = changes_against(_triple_results(), "passage_full", "json")
    assert (c["changed"], c["fixed"], c["broken"]) == (3, 1, 1)
    assert c["by_stratum"]["litigieux"] == {"changed": 2, "fixed": 0, "broken": 1}


def test_variant_metrics_agreements():
    df = _triple_results().filter(pl.col("variant") == "json")
    m = variant_metrics(df)
    # Toujours « Oui » : 1 + 0 + 2/3 + 1/2 sur 4 tâches.
    assert m["model_human_agreement"] == pytest.approx((1 + 0 + 2 / 3 + 1 / 2) / 4)
    assert m["human_human_agreement"] == pytest.approx((1 + 1 + 1 / 3 + 0) / 4)
    # Majorité définie sur a, b, c : juste sur a et c.
    assert m["majority_agreement"] == pytest.approx(2 / 3)
    assert m["by_stratum"]["unanime_faux"]["accept_rate"] == 1.0


def test_shared_call_keeps_each_row_key(tmp_path):
    # Même libellé, même code jugé, deux codes humains : un seul appel (même prompt),
    # mais chaque ligne garde sa clé dans le checkpoint.
    import asyncio
    from types import SimpleNamespace

    from src.agents.closers.match_verifier import MatchAssessment
    from src.evaluation.compare_verifier_variants import checkpoint_path, run_variants

    calls = []

    class FakeVerifier:
        mode = "json"
        guidelines = None

        def build_prompt(self, inp, guideline=None):
            return f"{inp.activity}|{inp.code}"

        def get_instructions(self):
            return "instructions"

        def get_output_type(self):
            return MatchAssessment

        async def __call__(self, inp):
            calls.append(inp.activity)
            return SimpleNamespace(
                is_match=True,
                match_score=90,
                alternative_code="0112Z",
                alternative_score=10,
                explanation="",
                p_match=1.0,
                tool_call_count=0,
                second_pass=None,
                attempt_count=1,
                guideline_fiches=None,
                guideline_score=None,
            )

    sample = pl.DataFrame(
        {
            "libelle": ["plats préparés", "plats préparés"],
            "current_code": ["1085Z", "1085Z"],
            "expected_code": ["5610C", "1085Z"],
        }
    )
    asyncio.run(run_variants(sample, {"json": FakeVerifier()}, str(tmp_path), 2, False, 0))
    assert len(calls) == 1
    written = pl.read_ndjson(checkpoint_path(str(tmp_path), "json"))
    assert sorted(written["expected_code"]) == ["1085Z", "5610C"]
