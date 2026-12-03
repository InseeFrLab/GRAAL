"""Extraction des fiches de consignes APE : des ODT du wiki SIRENE au parquet indexé.

Entrée : les fiches **anonymisées** (s3://projet-ape/guidelines/anonymized/<nomenclature>/),
une par fichier ODT, exportées du wiki SIRENE puis retravaillées sous LibreOffice.
Sortie : un parquet, une ligne par fiche, avec son texte nettoyé, les codes qu'elle
cite, son statut et un embedding pour la retrouver depuis un libellé.

Ce que le nettoyage retire, et pourquoi :

- les **commentaires** (`office:annotation`) et le **texte supprimé en modifications
  suivies** (`text:tracked-changes`) : discussions entre gestionnaires et états
  abandonnés, pas des consignes. Le texte inséré, lui, est dans le corps : on lit
  donc la fiche telle qu'elle serait si on acceptait toutes les modifications ;
- l'**en-tête de l'export wiki** (« Rédacteur : », « Date de modification : »,
  « Saisissez ici le résumé de la page... », « Codification APE (APE) ... »,
  « Modifié par ... ») ;
- les **sommaires** : la liste des titres de sections en tête de fiche, qui répète
  les titres à venir ;
- les **sections « courrier »** (exemples de courriers aux entreprises) : elles
  reformulent la consigne pour un déclarant et doublent la longueur de certaines
  fiches. Leur nombre de mots est gardé (`n_words_letters`) pour mesurer ce qu'on
  écarte.

Statut d'une fiche (`status`) :

- `active` : à indexer ;
- `supprimee` : marquée `_suppr` dans son nom, retirée du wiki ;
- `doublon` : copie d'une autre (« - Copie », « _version du ... », ou texte presque
  identique à une fiche plus longue, cf. DUPLICATE_JACCARD) — `duplicate_of` la nomme.

Les codes cités sont relevés dans le texte nettoyé (sous-classes, `46.19B` ou
`4619B`) et gardés s'ils existent dans la nomenclature (notices du graphe) : une
fiche qui cite un code supprimé ou mal saisi ne doit pas être rattachée à un code
inexistant. Les classes citées seules (`47.91`) sont gardées à part : une consigne
qui parle de la classe concerne toutes ses sous-classes.

Usage :
    uv run -m src.guidelines.fiches \
        --input s3://projet-ape/guidelines/anonymized/naf2008/ \
        --notices s3://projet-ape/notices/Notices-NAF2008-FR.parquet \
        --output data/guidelines/naf2008/fiches.parquet

Le même appel écrit, à côté, `passages.parquet` : les fiches actives découpées en
fenêtres d'environ PASSAGE_WORDS mots (cf. split_passages), chacune avec son propre
embedding. L'index par fiche ne voit que le début d'une fiche longue (cf.
embedding_text) ; l'index par passages retrouve une consigne où qu'elle soit écrite.
"""

import argparse
import io
import logging
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field

import polars as pl
from dotenv import load_dotenv

from src.utils import storage
from src.utils.logging import configure_logging

load_dotenv(override=True)
configure_logging()
logger = logging.getLogger(__name__)

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
}


def _tag(prefix: str, name: str) -> str:
    return f"{{{NS[prefix]}}}{name}"


# Éléments dont le contenu n'est pas la consigne : commentaires, texte supprimé,
# sommaires générés, déclarations de variables.
SKIPPED = {
    _tag("office", "annotation"),
    _tag("office", "annotation-end"),
    _tag("text", "tracked-changes"),
    _tag("text", "table-of-content"),
    _tag("text", "sequence-decls"),
    _tag("text", "variable-decls"),
}

# Lignes de l'en-tête d'export du wiki, et marques laissées par l'anonymisation.
BOILERPLATE = re.compile(
    r"^(?:"
    r"\[nom retiré\]"
    r"|R[ée]dacteurs?\s*:.*"
    r"|Date de modification\s*:.*"
    r"|Saisissez ici le résumé de la page.*"
    r"|Codification APE \(APE\).*"
    r"|Modifiée? par .*"
    r"|Fiche (?:mise à jour|modifiée) par .*"
    r"|Imprimer"
    r"|Commentaire ajouté"
    r"|MAJ-"
    r"|Wiki"
    r"|Data URI image"
    r"|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r")\s*$",
    re.IGNORECASE,
)

LETTER_HEADING = re.compile(r"courrier", re.IGNORECASE)

# Sous-classe, pointée ou non (46.19B, 4619B) ; classe pointée seule (47.91).
SUBCLASS = re.compile(r"(?<![\d.])(\d{2})\.?(\d{2})([A-Z])(?![A-Za-z\d])")
CLASS = re.compile(r"(?<![\d.])(\d{2})\.(\d{2})(?![\d.]|[A-Z])")

# Deux fiches dont les ensembles de 5-grammes de mots se recouvrent à ce point sont la
# même fiche ; la plus courte est un doublon de la plus longue.
DUPLICATE_JACCARD = 0.8
EXPLICIT_COPY = re.compile(r"(?:\s-\sCopie|_version du .*)$", re.IGNORECASE)
DELETED = re.compile(r"_suppr", re.IGNORECASE)

TITLE_PREFIX = re.compile(r"^(?:(TRT|REF|MAJ|DEF)[-_])*APE[-_ ]*", re.IGNORECASE)


@dataclass
class Block:
    kind: str  # "h", "p", "li", "row"
    text: str
    level: int = 0


@dataclass
class Fiche:
    source: str
    title: str
    kind: str
    text: str
    n_words_letters: int
    blocks: list[Block] = field(default_factory=list)


def inline_text(element) -> str:
    """Texte d'un paragraphe, sans les sous-éléments à ignorer (commentaires...)."""
    parts = [element.text or ""]
    for child in element:
        if child.tag in SKIPPED:
            pass
        elif child.tag == _tag("text", "s"):
            parts.append(" " * int(child.get(_tag("text", "c"), "1")))
        elif child.tag in (_tag("text", "tab"), _tag("text", "line-break")):
            parts.append(" ")
        else:
            parts.append(inline_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def iter_blocks(element, in_list: bool = False):
    """Les blocs de texte d'un élément ODT, dans l'ordre du document."""
    for child in element:
        tag = child.tag
        if tag in SKIPPED:
            continue
        if tag == _tag("text", "h"):
            level = int(child.get(_tag("text", "outline-level"), "1"))
            yield Block("h", _clean(inline_text(child)), level)
        elif tag == _tag("text", "p"):
            text = _clean(inline_text(child))
            # Un cadre ancré dans le paragraphe (zone de texte) porte ses propres blocs.
            frames = child.findall(".//draw:text-box", NS)
            if text:
                yield Block("li" if in_list else "p", text)
            for frame in frames:
                yield from iter_blocks(frame, in_list)
        elif tag == _tag("text", "list"):
            for item in child:
                yield from iter_blocks(item, in_list=True)
        elif tag == _tag("table", "table"):
            for row in child.iter(_tag("table", "table-row")):
                cells = [
                    _clean(" ".join(inline_text(p) for p in cell.iter(_tag("text", "p"))))
                    for cell in row
                    if cell.tag == _tag("table", "table-cell")
                ]
                cells = [c for c in cells if c]
                if cells:
                    yield Block("row", " | ".join(cells))
        else:
            # Sections, cadres, listes imbriquées... : on descend.
            yield from iter_blocks(child, in_list)


def title_and_kind(filename: str) -> tuple[str, str]:
    stem = os.path.splitext(os.path.basename(filename))[0]
    stem = EXPLICIT_COPY.sub("", stem)
    stem = re.sub(r"_suppr.*$", "", stem, flags=re.IGNORECASE)
    kind = "TRT" if re.match(r"^TRT", stem) else "REF" if re.search(r"REF", stem[:8]) else "APE"
    title = TITLE_PREFIX.sub("", stem).replace("_", " ").strip(" -")
    return title, kind


def clean_blocks(blocks: list[Block]) -> tuple[list[Block], int]:
    """Retire l'en-tête wiki, le sommaire et les sections « courrier ».

    Returns:
        Les blocs gardés, et le nombre de mots des sections « courrier » écartées.
    """
    blocks = [b for b in blocks if b.text and not BOILERPLATE.match(b.text)]
    headings = {b.text.lower().strip(" .:") for b in blocks if b.kind == "h"}
    kept: list[Block] = []
    letter_words = 0
    skip_below: int | None = None
    seen_heading = False
    for block in blocks:
        if block.kind == "h":
            if skip_below is not None and block.level <= skip_below:
                skip_below = None
            if skip_below is None and LETTER_HEADING.search(block.text):
                skip_below = block.level
        if skip_below is not None:
            letter_words += len(block.text.split())
            continue
        # Sommaire : un item de liste, avant le premier titre de section, qui répète
        # un titre de section à venir.
        if block.kind == "li" and not seen_heading and block.text.lower().strip(" .:") in headings:
            continue
        if block.kind == "h" and kept:
            seen_heading = True
        kept.append(block)
    return kept, letter_words


def render(blocks: list[Block]) -> str:
    lines = []
    for block in blocks:
        if block.kind == "h":
            lines.append(f"\n{'#' * min(block.level + 1, 4)} {block.text}")
        elif block.kind == "li":
            lines.append(f"- {block.text}")
        else:
            lines.append(block.text)
    return "\n".join(lines).strip()


def parse_fiche(data: bytes, source: str) -> Fiche:
    root = ET.fromstring(zipfile.ZipFile(io.BytesIO(data)).read("content.xml"))
    body = root.find("office:body/office:text", NS)
    blocks, letter_words = clean_blocks(list(iter_blocks(body)))
    title, kind = title_and_kind(source)
    # Le premier titre répète souvent le nom du fichier (« APE-Agent commercial »).
    if (
        blocks
        and blocks[0].kind == "h"
        and TITLE_PREFIX.sub("", blocks[0].text).strip(" -").lower() == title.lower()
    ):
        blocks = blocks[1:]
    return Fiche(source, title, kind, render(blocks), letter_words, blocks)


def cited_codes(text: str, valid: set[str] | None) -> tuple[list[str], list[str]]:
    """Sous-classes et classes citées, au format du graphe (`46.19B`, `47.91`)."""
    subclasses = {f"{a}.{b}{c}" for a, b, c in SUBCLASS.findall(text)}
    classes = {f"{a}.{b}" for a, b in CLASS.findall(text)}
    if valid is not None:
        subclasses &= valid
        valid_classes = {code[:5] for code in valid}
        classes &= valid_classes
    return sorted(subclasses), sorted(classes)


def _shingles(text: str, n: int = 5) -> set:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + n]) for i in range(max(len(words) - n + 1, 1))}


def assign_status(df: pl.DataFrame) -> pl.DataFrame:
    """`active`, `supprimee` ou `doublon` (cf. docstring du module)."""
    status = []
    duplicate_of: list[str | None] = []
    for source in df["source"]:
        if DELETED.search(source):
            status.append("supprimee")
        elif EXPLICIT_COPY.search(os.path.splitext(source)[0]):
            status.append("doublon")
        else:
            status.append("active")
        duplicate_of.append(None)
    # Quasi-doublons parmi les actives : la plus courte cède à la plus longue.
    order = sorted(
        (i for i, s in enumerate(status) if s == "active"), key=lambda i: -df["n_words"][i]
    )
    shingles = {i: _shingles(df["text"][i]) for i in order}
    for rank, i in enumerate(order):
        if status[i] != "active":
            continue
        for j in order[rank + 1 :]:
            if status[j] != "active":
                continue
            inter = len(shingles[i] & shingles[j])
            union = len(shingles[i] | shingles[j]) or 1
            if inter / union >= DUPLICATE_JACCARD:
                status[j] = "doublon"
                duplicate_of[j] = df["source"][i]
    # Copies explicites : rattachées à la fiche active qui porte le même titre.
    active_by_title = {
        t: s for s, t, st in zip(df["source"], df["title"], status) if st == "active"
    }
    for k, (source, title) in enumerate(zip(df["source"], df["title"])):
        if status[k] == "doublon" and duplicate_of[k] is None:
            duplicate_of[k] = active_by_title.get(title)
    return df.with_columns(
        pl.Series("status", status), pl.Series("duplicate_of", duplicate_of, dtype=pl.Utf8)
    )


def embedding_text(title: str, text: str, max_words: int = 250) -> str:
    """Ce qui représente la fiche pour la recherche : son titre (le métier ou
    l'activité dont elle traite) et le début de son texte."""
    return f"{title}\n{' '.join(text.split()[:max_words])}"


def embed(texts: list[str]) -> list[list[float]]:
    """Embeddings du modèle du graphe (EMBEDDING_MODEL), pour que fiches et libellés
    vivent dans le même espace que les codes."""
    from langchain_openai import OpenAIEmbeddings

    model = OpenAIEmbeddings(
        model=os.environ["EMBEDDING_MODEL"],
        openai_api_base=os.environ["URL_EMBEDDING_API"],
        openai_api_key=os.environ["OPENAI_API_KEY"],
        check_embedding_ctx_length=False,
    )
    return model.embed_documents(texts)


def list_odt(input_dir: str) -> list[tuple[str, bytes]]:
    if storage.is_s3_path(input_dir):
        fs = storage.get_file_system()
        paths = sorted(fs.glob(input_dir.rstrip("/").removeprefix("s3://") + "/*.odt"))
        return [(os.path.basename(p), fs.cat(p)) for p in paths]
    names = sorted(n for n in os.listdir(input_dir) if n.endswith(".odt"))
    return [(n, open(os.path.join(input_dir, n), "rb").read()) for n in names]


def valid_codes(notices_path: str | None) -> set[str] | None:
    if not notices_path:
        return None
    with storage.open_path(notices_path, "rb") as f:
        notices = pl.read_parquet(f)
    return set(notices.filter(pl.col("FINAL") == 1)["CODE"])


# Taille visée d'un passage, en mots. Assez court pour qu'un passage traite d'un seul
# cas (son embedding n'est pas une moyenne de sujets), assez long pour garder une
# règle et sa condition ensemble.
PASSAGE_WORDS = 150
PASSAGES_FILENAME = "passages.parquet"


def split_passages(text: str, window: int = PASSAGE_WORDS) -> list[str]:
    """Fenêtres d'environ `window` mots, coupées entre paragraphes, qui se recouvrent
    d'un paragraphe : une règle à cheval sur deux fenêtres est entière dans l'une
    d'elles. Un paragraphe de plus de deux fenêtres est coupé en mots."""
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        words = line.split()
        if len(words) > 2 * window:
            units += [" ".join(words[i : i + window]) for i in range(0, len(words), window)]
        else:
            units.append(line)
    passages: list[str] = []
    current: list[str] = []
    n_words = 0
    fresh = False  # la fenêtre en cours contient-elle autre chose que le recouvrement ?
    for unit in units:
        current.append(unit)
        n_words += len(unit.split())
        fresh = True
        if n_words >= window:
            passages.append("\n".join(current))
            current = [current[-1]] if len(current) > 1 else []
            n_words = sum(len(u.split()) for u in current)
            fresh = False
    if current and fresh:
        passages.append("\n".join(current))
    return passages


def build_passages(fiches: pl.DataFrame, valid: set[str] | None) -> pl.DataFrame:
    """Les passages des fiches actives, avec les codes que chacun cite."""
    rows = []
    for fiche in fiches.filter(pl.col("status") == "active").iter_rows(named=True):
        for position, text in enumerate(split_passages(fiche["text"])):
            subclasses, classes = cited_codes(text, valid)
            rows.append(
                {
                    "passage_id": f"{fiche['fiche_id']}#{position}",
                    "fiche_id": fiche["fiche_id"],
                    "title": fiche["title"],
                    "position": position,
                    "text": text,
                    "n_words": len(text.split()),
                    "codes": subclasses,
                    "classes": classes,
                }
            )
    return pl.DataFrame(rows)


def build(
    input_dir: str, notices_path: str | None, with_embeddings: bool = True
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Les fiches (une ligne chacune, tous statuts) et les passages des actives."""
    valid = valid_codes(notices_path)
    rows = []
    for name, data in list_odt(input_dir):
        fiche = parse_fiche(data, name)
        subclasses, classes = cited_codes(fiche.text, valid)
        rows.append(
            {
                "fiche_id": re.sub(r"\W+", "_", os.path.splitext(name)[0]).strip("_").lower(),
                "source": name,
                "title": fiche.title,
                "kind": fiche.kind,
                "text": fiche.text,
                "n_words": len(fiche.text.split()),
                "n_words_letters": fiche.n_words_letters,
                "codes": subclasses,
                "classes": classes,
            }
        )
    fiches = assign_status(pl.DataFrame(rows))
    passages = build_passages(fiches, valid)
    if with_embeddings:
        vectors = embed([embedding_text(t, x) for t, x in zip(fiches["title"], fiches["text"])])
        fiches = fiches.with_columns(pl.Series("embedding", vectors, dtype=pl.List(pl.Float32)))
        vectors = embed([f"{t}\n{x}" for t, x in zip(passages["title"], passages["text"])])
        passages = passages.with_columns(pl.Series("embedding", vectors, dtype=pl.List(pl.Float32)))
    return fiches, passages


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", default="s3://projet-ape/guidelines/anonymized/naf2008/")
    parser.add_argument("--notices", default="s3://projet-ape/notices/Notices-NAF2008-FR.parquet")
    parser.add_argument("--output", default="data/guidelines/naf2008/fiches.parquet")
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()

    df, passages = build(args.input, args.notices, with_embeddings=not args.no_embeddings)
    storage.makedirs(os.path.dirname(args.output) or ".")
    with storage.open_path(args.output, "wb") as f:
        df.write_parquet(f)
    passages_path = os.path.join(os.path.dirname(args.output), PASSAGES_FILENAME)
    with storage.open_path(passages_path, "wb") as f:
        passages.write_parquet(f)
    active = df.filter(pl.col("status") == "active")
    logger.info(
        f"{len(df)} fiches ({dict(df.group_by('status').len().iter_rows())}) -> {args.output}; "
        f"actives : {active['n_words'].sum()} mots, médiane {active['n_words'].median():.0f}, "
        f"{int((active['codes'].list.len() == 0).sum())} sans code cité; "
        f"{len(passages)} passages -> {passages_path}"
    )


if __name__ == "__main__":
    main()
