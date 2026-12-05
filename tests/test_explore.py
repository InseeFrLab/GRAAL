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
