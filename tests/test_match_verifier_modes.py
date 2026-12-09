"""Tests des modes du MatchVerifier et de leur comparaison (partie sans LLM).

Portent sur ce qui, faux, fausserait la comparaison sans que rien ne le signale :
`p_match` lu dans un appel d'outil, l'accroche privée au SDK qui capture ces logprobs,
le tirage stratifié et le comptage des verdicts qui changent.
"""

import os
from types import SimpleNamespace

# Le module des agents crée son client LLM à l'import : des valeurs factices suffisent,
# aucun appel n'est fait ici.
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:1")
os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("GENERATION_MODEL", "test-model")

import polars as pl  # noqa: E402

from agents import OpenAIChatCompletionsModel  # noqa: E402
from src.agents.closers.match_verifier import (  # noqa: E402
    MatchAssessment,
    _same_code,
    _verdict_tool,
    p_match_from_token_logprobs,
)
from src.evaluation.compare_verifier_variants import (  # noqa: E402
    build_sample,
    cascade_sweep_rows,
    paired_bootstrap,
    paired_changes,
    variant_metrics,
)


def _tok(token, logprob=0.0, top=()):
    return SimpleNamespace(
        token=token,
        logprob=logprob,
        top_logprobs=[SimpleNamespace(token=t, logprob=lp) for t, lp in top],
    )


def test_p_match_read_inside_tool_call_arguments():
    # Tel que vLLM le renvoie en mode `tool_verdict` : le booléen est dans les
    # arguments de l'appel, précédé d'un brouillon dans le bloc <think>.
    tokens = [
        _tok("<think>"),
        _tok('"is_match": '),
        _tok("true", top=[("true", -0.1), ("false", -2.3)]),
        _tok("</think>"),
        _tok('<tool_call>{"name": "soumettre_verdict", "arguments": {"is_match":'),
        _tok(" false", top=[(" false", -0.05), (" true", -3.0)]),
        _tok("}}</tool_call>"),
    ]
    p = p_match_from_token_logprobs(tokens)
    assert p is not None and p < 0.1


def test_p_match_absent_without_logprobs():
    assert p_match_from_token_logprobs(None) is None
    assert p_match_from_token_logprobs([]) is None


def test_sdk_still_exposes_the_hook_used_to_capture_logprobs():
    # _LogprobCapturingModel surcharge cette méthode privée : si le SDK la renomme,
    # la capture devient silencieusement inopérante et p_match vaut toujours None.
    assert callable(getattr(OpenAIChatCompletionsModel, "_fetch_response", None))


def test_verdict_tool_takes_exactly_the_assessment_schema():
    tool = _verdict_tool()
    assert tool.params_json_schema == MatchAssessment.model_json_schema()


def test_same_code_ignores_dots_and_case():
    assert _same_code("86.90F", "8690f")
    assert not _same_code("86.90F", "8690E")
    assert not _same_code(None, "8690E")


def _pairs_and_reference():
    rows = []
    for i in range(30):
        rows.append(
            {
                "libelle": f"libellé {i}",
                "current_code": "0111Z",
                "expected_code": "0111Z" if i % 2 else "0112Z",
                "expected_match": bool(i % 2),
            }
        )
    pairs = pl.DataFrame(rows)
    reference = pairs.select(
        "libelle",
        "current_code",
        "expected_code",
        pl.lit(True).alias("match_verifier_verdict"),
        # Les 10 premiers serrés (écart 10), les autres francs (écart 60).
        pl.Series("match_verifier_match_score", [80] * 30),
        pl.Series("match_verifier_alternative_score", [70 if i < 10 else 20 for i in range(30)]),
        pl.lit("0113Z").alias("match_verifier_alternative_code"),
        pl.lit(0.99).alias("match_verifier_p_match"),
        pl.lit(10.0).alias("match_verifier_duration_s"),
    )
    return pairs, reference


def test_build_sample_strata_and_weights(monkeypatch):
    import src.evaluation.compare_verifier_variants as cvv

    monkeypatch.setattr(cvv, "is_holdout", lambda _: True)
    pairs, reference = _pairs_and_reference()
    sample = build_sample(pairs, reference, n_samples=6, seed=0)
    counts = dict(sample.group_by("stratum").len().iter_rows())
    assert counts == {"serre": 2, "erreur": 2, "juste": 2}
    sizes = dict(sample.group_by("stratum").agg(pl.col("stratum_size").first()).iter_rows())
    # 10 serrés ; parmi les 20 francs, 10 erreurs (i pair) et 10 justes.
    assert sizes == {"serre": 10, "erreur": 10, "juste": 10}
    assert set(sample["weight"]) == {5.0}


def _results():
    key = {"current_code": "0111Z"}
    rows = []
    # (libellé, code attendu juste ?, verdict json, verdict tool_verdict, strate)
    for name, ok, v_json, v_tool, stratum in [
        ("a", False, True, False, "erreur"),  # corrigé
        ("b", True, True, False, "juste"),  # cassé
        ("c", True, True, True, "juste"),  # inchangé
    ]:
        for variant, verdict in (("json", v_json), ("tool_verdict", v_tool)):
            rows.append(
                {
                    "libelle": name,
                    **key,
                    "expected_code": "0111Z" if ok else "0112Z",
                    "expected_match": ok,
                    "stratum": stratum,
                    "variant": variant,
                    "verdict": verdict,
                    "alternative_code": "0112Z",
                    "duration_s": 1.0,
                    "weight": 1.0,
                }
            )
    return pl.DataFrame(rows)


def test_paired_changes_counts_fixed_and_broken():
    changes = paired_changes(_results(), "tool_verdict", "json")
    assert (changes["n"], changes["changed"], changes["fixed"], changes["broken"]) == (3, 2, 1, 1)
    assert changes["by_stratum"]["erreur"] == {"fixed": 1, "broken": 0}
    assert changes["by_stratum"]["juste"] == {"fixed": 0, "broken": 1}


def test_variant_metrics_recall_and_recovery():
    tool = _results().filter(pl.col("variant") == "tool_verdict")
    m = variant_metrics(tool, weighted=True)
    assert m["error_recall"] == 1.0
    assert m["false_rejection_rate"] == 0.5
    # L'erreur détectée a pour alternative le code attendu.
    assert m["alternative_recovers_expected"] == 1.0


def test_p_match_read_in_xml_tool_call():
    # Format des appels d'outil de qwen4 : paramètres en XML, booléen après un saut de
    # ligne ; la clé voisine is_match_score ne doit pas être prise pour lui.
    tokens = [
        _tok("<think>"),
        _tok("is_match true"),
        _tok("</think>"),
        _tok("<tool_call>\n<function=soumettre_verdict>\n"),
        _tok("<parameter=is"),
        _tok("_match>"),
        _tok("\n"),
        _tok("false", top=[("false", -0.1), ("true", -2.4)]),
        _tok("\n</parameter>\n<parameter=is_match_score>\n"),
        _tok("9", top=[("9", -0.1)]),
        _tok("\n</parameter>\n</function>\n</tool_call>"),
    ]
    p = p_match_from_token_logprobs(tokens)
    assert p is not None and p < 0.2


def test_build_sample_whole_population_keeps_both_parts(monkeypatch):
    import src.evaluation.compare_verifier_variants as cvv

    # Un libellé sur deux mis de côté ; population entière, sans tirage.
    monkeypatch.setattr(cvv, "is_holdout", lambda libelle: int(libelle.split()[-1]) % 2 == 0)
    pairs, reference = _pairs_and_reference()
    sample = build_sample(pairs, reference, n_samples=0, seed=0, population="all")
    assert len(sample) == len(pairs)
    assert set(sample["weight"]) == {1.0}
    holdout_only = build_sample(pairs, reference, n_samples=0, seed=0)
    assert set(holdout_only["part"]) <= {"holdout"}
    assert len(holdout_only) == int((sample["part"] == "holdout").sum())


def test_build_sample_without_reference_strata_on_human_code():
    pairs, _ = _pairs_and_reference()
    sample = build_sample(pairs, None, n_samples=0, seed=0, population="all")
    assert len(sample) == len(pairs)
    # pas de score de référence : ni `serre`, ni verdict de référence
    assert dict(sample.group_by("stratum").len().iter_rows()) == {"erreur": 15, "juste": 15}
    assert sample["reference_verdict"].is_null().all()


def test_paired_bootstrap_point_estimates_and_interval():
    b = paired_bootstrap(_results(), "tool_verdict", "json", draws=200)
    # json : l'erreur acceptée (rappel 0), aucun rejet ; tool_verdict : rappel 1,
    # un rejet à tort sur deux codes justes.
    assert b["n"] == 3
    assert (b["error_recall"]["against"], b["error_recall"]["variant"]) == (0.0, 1.0)
    assert b["false_rejection_rate"]["diff"] == 0.5
    m = b["false_rejection_rate"]
    assert m["ci_low"] <= m["diff"] <= m["ci_high"]
    # Mêmes verdicts des deux côtés : écart nul, intervalle réduit à zéro.
    same = paired_bootstrap(_results(), "json", "json", draws=50)
    assert same["verdict_accuracy"]["ci_low"] == same["verdict_accuracy"]["ci_high"] == 0.0


def test_build_sample_excludes_previous_draw(monkeypatch):
    import src.evaluation.compare_verifier_variants as cvv

    monkeypatch.setattr(cvv, "is_holdout", lambda _: True)
    pairs, reference = _pairs_and_reference()
    first = build_sample(pairs, reference, n_samples=6, seed=0)
    second = build_sample(pairs, reference, n_samples=6, seed=1, exclude=first)
    key = ["libelle", "current_code", "expected_code"]
    assert len(second.join(first.select(key), on=key, how="semi")) == 0
    # Poids rapportés à la strate entière (10 paires par strate, 2 tirées).
    assert set(second["weight"]) == {5.0}


def test_assessment_model_default_is_unchanged_and_strict_differs():
    from src.agents.closers.match_verifier import (
        ALTERNATIVE_WINS_MARGIN,
        INCOMPATIBLE_BELOW,
        assessment_model,
    )

    assert assessment_model(ALTERNATIVE_WINS_MARGIN, INCOMPATIBLE_BELOW) is MatchAssessment
    strict = assessment_model(0, INCOMPATIBLE_BELOW).model_json_schema()
    base = MatchAssessment.model_json_schema()
    assert list(strict["properties"]) == list(base["properties"])
    assert strict["properties"]["is_match"] != base["properties"]["is_match"]
    assert "au moins aussi bien" in strict["properties"]["is_match"]["description"]


def test_cascade_sweep_rows_escalates_rejections_and_doubtful_accepts(tmp_path):
    import json

    key = {"current_code": "0111Z", "expected_code": "0111Z"}
    # a : json rejette ; b : json accepte, p_match 0,95 ; c : json accepte, sûr
    fast = [
        {
            "libelle": "a",
            **key,
            "verdict": False,
            "match_score": 30,
            "alternative_score": 80,
            "p_match": 0.01,
            "duration_s": 1.0,
            "alternative_code": "0112Z",
        },
        {
            "libelle": "b",
            **key,
            "verdict": True,
            "match_score": 70,
            "alternative_score": 60,
            "p_match": 0.95,
            "duration_s": 1.0,
            "alternative_code": "0112Z",
        },
        {
            "libelle": "c",
            **key,
            "verdict": True,
            "match_score": 90,
            "alternative_score": 10,
            "p_match": 0.99999,
            "duration_s": 1.0,
            "alternative_code": "0112Z",
        },
    ]
    slow = [{**r, "verdict": not r["verdict"], "duration_s": 5.0} for r in fast]
    for name, rows in (("json", fast), ("explore_skills", slow)):
        with open(tmp_path / f"{name}.checkpoint.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    df = cascade_sweep_rows(str(tmp_path))

    def escalated(variant):
        part = df.filter(pl.col("variant") == variant).sort("libelle")
        return part["escalated"].to_list(), part["duration_s"].to_list()

    assert escalated("rejet") == ([True, False, False], [6.0, 1.0, 1.0])
    assert escalated("p<0.99")[0] == [True, True, False]
    # écart b = 10 : repris sous 15, pas sous 10
    assert escalated("ecart<15")[0] == [True, True, False]
    assert escalated("ecart<10")[0] == [True, False, False]
    # la ligne reprise prend le verdict du second vérificateur
    rejet = df.filter(pl.col("variant") == "rejet").sort("libelle")["verdict"].to_list()
    assert rejet == [True, True, True]
