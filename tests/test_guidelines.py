"""Tests de l'extraction des fiches de consignes (partie sans embeddings).

Portent sur ce qui, faux, mettrait dans le prompt du vérificateur autre chose que la
consigne : commentaires, texte supprimé, en-tête du wiki, sommaire, courriers, ou un
code cité qui n'existe pas.
"""

import io
import zipfile

import polars as pl

from src.guidelines.fiches import assign_status, cited_codes, parse_fiche, title_and_kind
from src.guidelines.index import cites

NS = (
    'xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
    'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" '
    'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" '
    'xmlns:dc="http://purl.org/dc/elements/1.1/"'
)


def _odt(body: str) -> bytes:
    content = f"<office:document-content {NS}><office:body><office:text>{body}</office:text></office:body></office:document-content>"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        z.writestr("content.xml", content)
    return buf.getvalue()


BODY = """
<text:tracked-changes><text:changed-region><text:deletion>
  <text:p>Ancienne consigne en 47.91A supprimée</text:p>
</text:deletion></text:changed-region></text:tracked-changes>
<text:h text:outline-level="1">APE-Agent commercial</text:h>
<text:p>Rédacteur : </text:p>
<text:p>[nom retiré]</text:p>
<text:p>Date de modification : 28/08/2024</text:p>
<text:p>Saisissez ici le résumé de la page...</text:p>
<text:list><text:list-item><text:p>I. Procédure</text:p></text:list-item>
<text:list-item><text:p>II. Exemple de courrier</text:p></text:list-item></text:list>
<text:h text:outline-level="2">I. Procédure</text:h>
<text:p>Par défaut on code en 46.19B.<office:annotation><dc:creator></dc:creator>
  <text:p>Je propose 46.18Z</text:p></office:annotation> Sinon 4613Z.</text:p>
<table:table><table:table-row>
  <table:table-cell><text:p>47.91</text:p></table:table-cell>
  <table:table-cell><text:p>Vente à distance</text:p></table:table-cell>
</table:table-row></table:table>
<text:h text:outline-level="2">II. Exemple de courrier</text:h>
<text:p>Madame, Monsieur, votre activité relève du 99.99Z.</text:p>
<text:h text:outline-level="2">III. Après le courrier</text:h>
<text:p>Fin.</text:p>
"""


def test_parse_keeps_the_guideline_and_drops_the_rest():
    fiche = parse_fiche(_odt(BODY), "APE-Agent commercial.odt")
    text = fiche.text
    assert fiche.title == "Agent commercial" and fiche.kind == "APE"
    assert "Par défaut on code en 46.19B. Sinon 4613Z." in text
    assert "47.91 | Vente à distance" in text
    for absent in (
        "supprimée",  # texte supprimé en modifications suivies
        "46.18Z",  # commentaire
        "Rédacteur",
        "nom retiré",
        "Date de modification",
        "Saisissez",
        "Madame",  # section courrier
        "APE-Agent commercial",  # titre qui répète le nom du fichier
    ):
        assert absent not in text, absent
    # Le sommaire (items qui répètent les titres) est retiré.
    assert "- I. Procédure" not in text
    assert fiche.n_words_letters > 0


def test_letter_section_ends_at_next_heading_of_same_level():
    fiche = parse_fiche(_odt(BODY), "APE-Agent commercial.odt")
    assert "Fin." not in fiche.text  # le titre « III. Après le courrier » contient « courrier »
    body = BODY.replace("III. Après le courrier", "III. Suite")
    assert "Fin." in parse_fiche(_odt(body), "APE-Agent commercial.odt").text


def test_cited_codes_keep_only_existing_codes():
    subclasses, classes = cited_codes(
        "46.19B, 4613Z, 99.99Z, classe 47.91, le 12.05.2024", {"46.19B", "46.13Z", "47.91A"}
    )
    assert subclasses == ["46.13Z", "46.19B"]
    assert classes == ["47.91"]


def test_title_and_kind():
    assert title_and_kind("TRT-APE-Les SISA et les SCM.odt") == ("Les SISA et les SCM", "TRT")
    assert title_and_kind("APE-REF-Societes des professions liberales.odt")[1] == "REF"
    assert title_and_kind("APE_commerce spécialisé - Copie.odt")[0] == "commerce spécialisé"


def test_status_deleted_copies_and_near_duplicates():
    long_text = " ".join(f"mot{i}" for i in range(200))
    df = pl.DataFrame(
        {
            "source": [
                "APE-A.odt",
                "APE-A - Copie.odt",
                "APE-B_suppr.odt",
                "APE-C.odt",
                "APE-D.odt",
            ],
            "title": ["A", "A", "B", "C", "D"],
            "text": [long_text, long_text, "x", long_text + " fin", "autre chose " * 30],
            "n_words": [200, 200, 1, 201, 60],
        }
    )
    out = dict(zip(df["source"], assign_status(df).select("status", "duplicate_of").rows()))
    assert out["APE-B_suppr.odt"][0] == "supprimee"
    assert out["APE-A - Copie.odt"][0] == "doublon"
    # A et C quasi identiques : la plus courte (A) cède à la plus longue (C).
    assert out["APE-C.odt"] == ("active", None)
    assert out["APE-A.odt"] == ("doublon", "APE-C.odt")
    assert out["APE-D.odt"][0] == "active"


def test_cites_by_subclass_or_class():
    assert cites(["46.19B"], [], "4619B")
    assert cites([], ["47.91"], "47.91A")
    assert not cites(["46.19B"], ["47.91"], "4618Z")


def test_placebo_pick_is_stable_and_avoids_relevant_fiches():
    from src.guidelines.index import _placebo_pick

    rows = [
        {"fiche_id": f"f{i}", "codes": ["46.19B"] if i < 3 else [], "classes": []}
        for i in range(10)
    ]
    picked = _placebo_pick(rows, "agent commercial", "4619B", avoid={"f3", "f4"}, n=2)
    ids = {r["fiche_id"] for r in picked}
    assert len(ids) == 2
    assert not ids & {"f0", "f1", "f2", "f3", "f4"}  # citent le code, ou trop proches
    again = _placebo_pick(rows, "agent commercial", "4619B", avoid={"f3", "f4"}, n=2)
    assert [r["fiche_id"] for r in again] == [r["fiche_id"] for r in picked]
