"""Mode `explore` du MatchVerifier : skills, recherche par mots dans les notices,
journal des outils appelés (sans LLM ni base)."""

import os

os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:1")
os.environ.setdefault("OPENAI_API_KEY", "test")
os.environ.setdefault("GENERATION_MODEL", "test-model")

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402

from src.agents.closers.explore import (  # noqa: E402
    NoticeSearch,
    SkillLibrary,
    explore_instructions,
    parse_skill,
)
from src.agents.closers.match_verifier import VERDICT_TOOL_NAME, _tools_used  # noqa: E402

SKILL = """---
name: immobilier
description: Charger quand le libellé parle de location.
codes: [68.20A, 68.20B]
sources: [fiche_a, fiche_b]
statut: brouillon
---

## Méthode

1. Bureaux : 68.20B [fiche_a].
"""


def test_parse_skill_and_library(tmp_path):
    skill = parse_skill(SKILL)
    assert skill.name == "immobilier"
    assert skill.codes == ["68.20A", "68.20B"]
    assert skill.sources == ["fiche_a", "fiche_b"]
    assert skill.body.startswith("## Méthode")
    (tmp_path / "immobilier.md").write_text(SKILL)
    (tmp_path / "notes.txt").write_text("ignoré")
    lib = SkillLibrary.load(str(tmp_path))
    assert "`immobilier` : Charger quand" in lib.index_text()
    assert lib.read("`immobilier`").startswith("## Méthode")
    assert "inconnu" in lib.read("autre")
    with pytest.raises(ValueError):
        parse_skill("pas d'en-tête")


def _search():
    rows = [
        {
            "code": "68.20B",
            "name": "Location de terrains et d'autres biens immobiliers",
            "inc": "Cette sous-classe comprend :\n- la location d'immeubles non résidentiels (bureaux)",
            "inc2": float("nan"),
            "exc": None,
        },
        {
            "code": "43.29A",
            "name": "Travaux d'isolation",
            "inc": "Cette sous-classe comprend :\n- les travaux d'isolation thermique",
            "inc2": None,
            "exc": "Cette sous-classe ne comprend pas :\n- l'étanchéité des toitures (cf. 43.91B)",
        },
    ]
    return NoticeSearch(None, *NoticeSearch.index_rows(rows))


def test_keyword_search_folds_accents_and_plurals():
    search = _search()
    hits = search.keyword("Location de bureau")
    assert [h["code"] for h in hits] == ["68.20B"]
    assert hits[0]["rubrique"] == "comprend"
    exc = search.keyword("etancheite toiture")
    assert exc[0]["code"] == "43.29A" and exc[0]["rubrique"] == "ne comprend pas"
    assert "43.91B" in exc[0]["ligne"]
    # Les en-têtes « Cette sous-classe… » ne sont pas des lignes de notice.
    assert not search.keyword("sous-classe comprend")
    assert search.keyword("de la") == []


def test_tools_used_lists_reads_and_skill_names():
    def call(name, arguments="{}"):
        return SimpleNamespace(
            type="tool_call_item", raw_item=SimpleNamespace(name=name, arguments=arguments)
        )

    result = SimpleNamespace(
        new_items=[
            call("chercher_notices"),
            SimpleNamespace(type="tool_call_output_item"),
            call("charger_skill", '{"nom": "immobilier"}'),
            call(VERDICT_TOOL_NAME),
        ]
    )
    assert _tools_used(result) == ["chercher_notices", "charger_skill:immobilier"]


def test_explore_instructions_list_only_available_tools(tmp_path):
    bare = explore_instructions(8, False, None, VERDICT_TOOL_NAME)
    assert "chercher_consignes" not in bare and "charger_skill" not in bare
    assert "7 tours" in bare
    (tmp_path / "immobilier.md").write_text(SKILL)
    full = explore_instructions(8, True, SkillLibrary.load(str(tmp_path)), VERDICT_TOOL_NAME)
    assert "chercher_consignes" in full and "`immobilier`" in full


def test_cascade_escalates_on_trigger_only():
    import asyncio

    from src.agents.closers.cascade import CascadeVerifier, should_escalate

    assert should_escalate("rejet", False, 90, 10)
    assert not should_escalate("rejet", True, 60, 55)
    assert should_escalate("serre", True, 60, 55)
    assert not should_escalate("serre", True, 90, 10)
    with pytest.raises(ValueError):
        should_escalate("autre", True, 0, 0)

    class Fake:
        guidelines = None
        skills = None

        def __init__(self, is_match, score):
            self.is_match, self.score, self.calls = is_match, score, 0

        async def __call__(self, inp):
            self.calls += 1
            return SimpleNamespace(
                is_match=self.is_match, match_score=self.score, alternative_score=10
            )

    fast, slow = Fake(False, 30), Fake(True, 90)
    out = asyncio.run(CascadeVerifier(fast, slow, "rejet")(None))
    assert out.is_match and out.escalated and slow.calls == 1
    fast, slow = Fake(True, 90), Fake(False, 20)
    out = asyncio.run(CascadeVerifier(fast, slow, "serre")(None))
    assert out.is_match and out.escalated is False and slow.calls == 0


def test_replay_cascade_takes_slow_row_when_triggered(tmp_path):
    import json

    import polars as pl

    from src.evaluation.compare_verifier_variants import checkpoint_path, replay_cascade

    def row(lib, verdict, match, alt, dur, code="0112Z"):
        return {"libelle": lib, "current_code": "0111Z", "expected_code": "0111Z",
                "verdict": verdict, "match_score": match, "alternative_score": alt,
                "alternative_code": code, "duration_s": dur}  # fmt: skip

    for variant, rows in {
        "json": [row("a", False, 30, 80, 1.0), row("b", True, 90, 10, 1.0)],
        "explore_skills": [row("a", True, 85, 40, 2.0, "0113Z"), row("b", False, 20, 90, 2.0)],
    }.items():
        with open(checkpoint_path(str(tmp_path), variant), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    stats = replay_cascade(str(tmp_path), "cascade_rejet")
    assert stats == {"rows": 2, "escalated": 1, "missing": 0}
    out = {
        r["libelle"]: r
        for r in pl.read_ndjson(checkpoint_path(str(tmp_path), "cascade_rejet")).iter_rows(
            named=True
        )
    }
    assert out["a"]["verdict"] and out["a"]["escalated"] and out["a"]["duration_s"] == 3.0
    assert out["a"]["alternative_code"] == "0113Z"
    assert out["b"]["verdict"] and out["b"]["escalated"] is False


def test_skill_hints_match_codes_with_or_without_dot(tmp_path):
    from src.agents.closers.explore import skill_hint_line

    (tmp_path / "immobilier.md").write_text(SKILL)
    lib = SkillLibrary.load(str(tmp_path))
    assert lib.covering("6820B") == ["immobilier"] == lib.covering("68.20B")
    assert skill_hint_line(lib, "6820A").endswith("`immobilier`.")
    assert skill_hint_line(lib, "4329A").endswith("aucun.")
    bare = explore_instructions(8, True, lib, VERDICT_TOOL_NAME)
    hinted = explore_instructions(8, True, lib, VERDICT_TOOL_NAME, skill_hints=True)
    assert hinted.startswith(bare) and "citent le code jugé" in hinted
