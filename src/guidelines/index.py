"""Retrouver les consignes pertinentes pour un libellé, et les mettre en forme pour un prompt.

Deux choix, séparés parce qu'ils n'ont pas la même contrainte :

- **ce qu'on cherche** (`unit`) : la fiche entière, représentée par son titre et son
  début (`fiche`), ou des passages d'environ 150 mots (`passage`, cf.
  fiches.split_passages). Le second retrouve une consigne écrite loin dans une fiche
  longue, que le premier ne voit pas ;
- **ce qu'on montre** (`content`) : la fiche entière (`full`, plafonnée à
  FULL_MAX_WORDS), ou le passage retrouvé avec son contexte (`passage_ctx` : le début
  de la fiche, qui pose souvent la règle générale, puis le passage et ses voisins). Une
  fiche courte est montrée entière dans les deux cas : la couper ne ferait que perdre
  les conditions d'une règle.

Le classement est la similarité cosinus entre le libellé et la fiche (ou le passage),
plus un bonus optionnel (`rerank_bonus`) quand elle cite le code jugé : entre deux
fiches à peu près aussi proches du libellé, celle qui parle du code en jeu est la plus
utile. Une fiche n'est retenue qu'au-dessus de `min_score`, et le score brut (sans
bonus) est rendu pour pouvoir rejouer un seuil plus haut après coup.

`GuidelineProvider` assemble l'index et une configuration (`GuidelineConfig`) en un
objet que le MatchVerifier interroge par (libellé, code). Il garde en cache
l'embedding des libellés ; `prefetch` les calcule par lots, avant un run d'évaluation.

Le sous-programme `coverage` mesure, sans modèle génératif, combien de paires NAF 2008
mises de côté recevraient une fiche et si elle cite le code humain (cf. coverage.md).

Usage :
    uv run -m src.guidelines.index coverage --unit passage \
        --output-dir data/guidelines/naf2008
"""

import argparse
import logging
import hashlib
import os
import random
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from dotenv import load_dotenv

from src.guidelines.fiches import PASSAGES_FILENAME
from src.utils import storage
from src.utils.logging import configure_logging

load_dotenv(override=True)
configure_logging()
logger = logging.getLogger(__name__)

# Même préfixe que la recherche de codes du graphe (Graph.get_closest_codes).
QUERY_PREFIX = "query : "
THRESHOLDS = (0.4, 0.5, 0.6, 0.7)
DEFAULT_FICHES = "data/guidelines/naf2008/fiches.parquet"

# Au-delà, une fiche montrée « entière » est tronquée (p90 des fiches retrouvées : ~1 070).
FULL_MAX_WORDS = 1200
# En-dessous, une fiche est toujours montrée entière, quel que soit `content`.
SHORT_FICHE_WORDS = 400
# Début de fiche montré avant le passage retrouvé, en mode `passage_ctx`.
INTRO_WORDS = 120


def _normalize(code: str | None) -> str:
    return (code or "").replace(".", "").strip().upper()


def cites(codes: list[str], classes: list[str], code: str | None) -> bool:
    """Le texte cite-t-il ce code, comme sous-classe ou par sa classe ?"""
    target = _normalize(code)
    if not target:
        return False
    return target in {_normalize(c) for c in codes} or target[:4] in {
        _normalize(c) for c in classes
    }


def _truncate(text: str, max_words: int) -> str:
    """Les premières lignes du texte jusqu'à `max_words` mots, coupure marquée « […] »."""
    if len(text.split()) <= max_words:
        return text
    kept, n = [], 0
    for line in text.split("\n"):
        w = len(line.split())
        if n + w > max_words:
            remaining = max_words - n
            if remaining > 20:
                kept.append(" ".join(line.split()[:remaining]) + " […]")
            else:
                kept.append("[…]")
            break
        kept.append(line)
        n += w
    return "\n".join(kept)


@dataclass(frozen=True)
class GuidelineConfig:
    """Comment retrouver et montrer les consignes (cf. docstring du module)."""

    unit: str = "passage"  # "fiche" | "passage"
    content: str = "full"  # "full" | "passage_ctx"
    k: int = 1  # nombre de fiches distinctes montrées
    rerank_bonus: float = 0.0
    min_score: float = 0.60
    framing: str = "authoritative"  # "authoritative" | "neutral"
    # Témoin : montre, aux mêmes paires (même seuil sur la vraie fiche), une fiche
    # tirée au hasard qui ne cite pas le code jugé et ne fait pas partie des plus
    # proches. Sépare l'effet du contenu de celui d'un texte de consignes en plus.
    placebo: bool = False

    def __post_init__(self):
        if self.unit not in ("fiche", "passage"):
            raise ValueError(f"unit inconnue : {self.unit!r}")
        if self.content not in ("full", "passage_ctx"):
            raise ValueError(f"content inconnu : {self.content!r}")
        if self.framing not in ("authoritative", "neutral"):
            raise ValueError(f"framing inconnu : {self.framing!r}")


@dataclass
class Hit:
    fiche_id: str
    title: str
    score: float  # similarité brute
    rank_score: float  # similarité + bonus éventuel
    position: int | None  # passage retrouvé (None : index par fiche)
    cites_code: bool


@dataclass
class GuidelineContext:
    """Les consignes retenues pour une paire, prêtes pour le prompt."""

    text: str
    framing: str
    fiche_ids: list[str] = field(default_factory=list)
    titles: list[str] = field(default_factory=list)
    score: float = 0.0  # score brut de la première fiche


class GuidelineIndex:
    def __init__(self, fiches: pl.DataFrame, passages: pl.DataFrame | None = None):
        self.fiches = fiches.filter(pl.col("status") == "active")
        self._fiche_rows = self.fiches.drop("embedding").to_dicts()
        self._fiche_by_id = {r["fiche_id"]: r for r in self._fiche_rows}
        self.fiche_matrix = self._matrix(self.fiches)
        self.passages = passages
        if passages is not None:
            self._passage_rows = passages.drop("embedding").to_dicts()
            self.passage_matrix = self._matrix(passages)
            self._passages_by_fiche: dict[str, list[str]] = {}
            for row in sorted(self._passage_rows, key=lambda r: (r["fiche_id"], r["position"])):
                self._passages_by_fiche.setdefault(row["fiche_id"], []).append(row["text"])

    @staticmethod
    def _matrix(df: pl.DataFrame) -> np.ndarray:
        m = np.asarray(df["embedding"].to_list(), dtype=np.float32)
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    @classmethod
    def load(cls, fiches_path: str = DEFAULT_FICHES) -> "GuidelineIndex":
        with storage.open_path(fiches_path, "rb") as f:
            fiches = pl.read_parquet(f)
        passages_path = os.path.join(os.path.dirname(fiches_path), PASSAGES_FILENAME)
        passages = None
        if storage.path_exists(passages_path):
            with storage.open_path(passages_path, "rb") as f:
                passages = pl.read_parquet(f)
        return cls(fiches, passages)

    @staticmethod
    def embed_queries(texts: list[str]) -> np.ndarray:
        from src.guidelines.fiches import embed

        vectors = np.asarray(embed([QUERY_PREFIX + t for t in texts]), dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def retrieve(
        self,
        vector: np.ndarray,
        code: str | None = None,
        unit: str = "fiche",
        k: int = 1,
        rerank_bonus: float = 0.0,
    ) -> list[Hit]:
        """Les k meilleures fiches distinctes (une fiche n'est comptée qu'une fois, par
        son meilleur passage)."""
        if unit == "passage":
            if self.passages is None:
                raise ValueError("index sans passages : reconstruire avec src.guidelines.fiches")
            rows, matrix = self._passage_rows, self.passage_matrix
        else:
            rows, matrix = self._fiche_rows, self.fiche_matrix
        scores = matrix @ vector
        cited = np.array([cites(r["codes"], r["classes"], code) for r in rows]) if code else None
        rank = scores + (rerank_bonus * cited if cited is not None else 0.0)
        hits: list[Hit] = []
        seen: set[str] = set()
        for i in np.argsort(-rank):
            row = rows[i]
            if row["fiche_id"] in seen:
                continue
            seen.add(row["fiche_id"])
            hits.append(
                Hit(
                    fiche_id=row["fiche_id"],
                    title=row["title"],
                    score=float(scores[i]),
                    rank_score=float(rank[i]),
                    position=row.get("position") if unit == "passage" else None,
                    cites_code=bool(cited[i]) if cited is not None else False,
                )
            )
            if len(hits) == k:
                break
        return hits

    def render(self, hit: Hit, content: str) -> str:
        """Le texte de la fiche à montrer pour ce résultat."""
        fiche = self._fiche_by_id[hit.fiche_id]
        text = fiche["text"]
        if content == "full" or fiche["n_words"] <= SHORT_FICHE_WORDS:
            return _truncate(text, FULL_MAX_WORDS)
        passages = self._passages_by_fiche.get(hit.fiche_id, [])
        position = hit.position or 0
        if not passages:
            return _truncate(text, FULL_MAX_WORDS)
        intro = _truncate(passages[0], INTRO_WORDS)
        lines: list[str] = []
        for p in passages[max(position - 1, 0) : position + 2]:
            for line in p.split("\n"):
                if line not in lines:  # les passages se recouvrent d'un paragraphe
                    lines.append(line)
        body = "\n".join(lines)
        if position <= 1:
            # Le début de la fiche est déjà dans la fenêtre montrée.
            return body + "\n[…]"
        return f"{intro}\n[…]\n{body}\n[…]"


class GuidelineProvider:
    """Un index et une configuration : ce que le MatchVerifier interroge."""

    def __init__(self, index: GuidelineIndex, config: GuidelineConfig):
        self.index = index
        self.config = config
        self._vectors: dict[str, np.ndarray] = {}

    def with_config(self, **changes) -> "GuidelineProvider":
        """Le même index et le même cache de libellés, une configuration modifiée."""
        from dataclasses import replace

        other = GuidelineProvider(self.index, replace(self.config, **changes))
        other._vectors = self._vectors
        return other

    def prefetch(self, libelles: list[str], batch: int = 256) -> None:
        todo = [t for t in dict.fromkeys(libelles) if t not in self._vectors]
        for start in range(0, len(todo), batch):
            chunk = todo[start : start + batch]
            for text, vec in zip(chunk, self.index.embed_queries(chunk)):
                self._vectors[text] = vec

    def _placebo_hits(self, activity: str, code: str | None, real: list[Hit]) -> list[Hit]:
        near = self.index.retrieve(self._vectors[activity], unit="fiche", k=10)
        avoid = {h.fiche_id for h in near} | {h.fiche_id for h in real}
        picked = _placebo_pick(self.index._fiche_rows, activity, code, avoid, len(real))
        return [
            Hit(r["fiche_id"], r["title"], h.score, h.score, None, False)
            for r, h in zip(picked, real)
        ]

    def lookup(
        self, activity: str, code: str | None, exclude: set[str] = frozenset()
    ) -> GuidelineContext | None:
        """Les consignes pour ce libellé, ou None si aucune fiche n'atteint min_score.
        `exclude` : fiches déjà montrées (second appel du mode `second_pass`)."""
        if activity not in self._vectors:
            self.prefetch([activity])
        c = self.config
        hits = self.index.retrieve(
            self._vectors[activity],
            code=code,
            unit=c.unit,
            k=c.k + len(exclude),
            rerank_bonus=c.rerank_bonus,
        )
        hits = [h for h in hits if h.fiche_id not in exclude and h.score >= c.min_score][: c.k]
        if not hits:
            return None
        if c.placebo:
            hits = self._placebo_hits(activity, code, hits)
        blocks = [f"Fiche « {h.title} » :\n{self.index.render(h, c.content)}" for h in hits]
        return GuidelineContext(
            text="\n\n".join(blocks),
            framing=c.framing,
            fiche_ids=[h.fiche_id for h in hits],
            titles=[h.title for h in hits],
            score=hits[0].score,
        )


def _placebo_pick(rows: list[dict], activity: str, code: str | None, avoid: set[str], n: int):
    """`n` fiches tirées au hasard (graine : le libellé et le code, donc stable d'un run
    à l'autre), hors `avoid` et hors fiches qui citent le code jugé."""
    candidates = [
        r
        for r in rows
        if r["fiche_id"] not in avoid and not (code and cites(r["codes"], r["classes"], code))
    ]
    seed = int(hashlib.sha256(f"{activity}|{code}".encode()).hexdigest()[:16], 16)
    return random.Random(seed).sample(candidates, min(n, len(candidates)))


def coverage_pairs(
    index: GuidelineIndex, pairs: pl.DataFrame, unit: str = "fiche", k: int = 3
) -> pl.DataFrame:
    """Par paire : les k fiches les plus proches et ce qu'elles citent."""
    provider = GuidelineProvider(index, GuidelineConfig(unit=unit))
    provider.prefetch(pairs["libelle"].unique().to_list())
    any_cites = {_normalize(c) for codes in index.fiches["codes"] for c in codes}
    fiche = index._fiche_by_id
    out = []
    for row in pairs.iter_rows(named=True):
        hits = index.retrieve(provider._vectors[row["libelle"]], unit=unit, k=k)

        def fiche_cites(h, code):
            return cites(fiche[h.fiche_id]["codes"], fiche[h.fiche_id]["classes"], code)

        out.append(
            {
                **row,
                "top_titles": [h.title for h in hits],
                "top_scores": [h.score for h in hits],
                "top1_score": hits[0].score,
                "top1_cites_current": fiche_cites(hits[0], row["current_code"]),
                "top1_cites_expected": fiche_cites(hits[0], row["expected_code"]),
                "topk_cites_expected": any(fiche_cites(h, row["expected_code"]) for h in hits),
                "expected_cited_somewhere": _normalize(row["expected_code"]) in any_cites,
            }
        )
    return pl.DataFrame(out)


def _pct(x) -> str:
    return "—" if x is None or x != x else f"{100 * x:.1f}%"


def coverage_report(df: pl.DataFrame, k: int, unit: str) -> str:
    q = df["top1_score"].quantile
    lines = [
        "# Couverture des fiches de consignes sur les paires NAF 2008 mises de côté",
        "",
        f"Index par **{unit}**. {len(df)} paires (libellé, code de production, code humain), "
        f"dont {int((~df['expected_match']).sum())} erreurs de production. Fiches actives "
        "uniquement. Méthode : cf. `src.guidelines.index`.",
        "",
        f"Similarité de la fiche la plus proche : p10 {q(0.1):.2f}, médiane {q(0.5):.2f}, "
        f"p90 {q(0.9):.2f}.",
        "",
        f"Plafond : le code humain est cité par au moins une fiche dans "
        f"{_pct(df['expected_cited_somewhere'].mean())} des paires "
        f"({_pct(df.filter(~pl.col('expected_match'))['expected_cited_somewhere'].mean())} "
        "des erreurs).",
        "",
        "| Seuil de similarité | Paires qui reçoivent une fiche | La fiche cite le code jugé | "
        "Erreurs qui reçoivent une fiche | … dont la fiche (top 1) cite le code humain | "
        f"… dont une des {k} premières cite le code humain |",
        "|---|---|---|---|---|---|",
    ]
    for t in THRESHOLDS:
        got = df.filter(pl.col("top1_score") >= t)
        err = df.filter(~pl.col("expected_match"))
        err_got = err.filter(pl.col("top1_score") >= t)
        lines.append(
            f"| {t:.2f} | {_pct(len(got) / len(df))} | "
            f"{_pct(got['top1_cites_current'].mean() if len(got) else None)} | "
            f"{_pct(len(err_got) / len(err) if len(err) else None)} | "
            f"{_pct(err_got['top1_cites_expected'].mean() if len(err_got) else None)} | "
            f"{_pct(err_got['topk_cites_expected'].mean() if len(err_got) else None)} |"
        )
    lines += [
        "",
        "Lecture : « cite le code humain » est une mesure indirecte de pertinence. Une fiche "
        "peut citer un code pour l'exclure, et une fiche pertinente peut parler d'une classe "
        "sans citer la sous-classe.",
        "",
        "_Version agrégée, sans aucun libellé (données soumises au secret statistique)._",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    from src.evaluation.conventions_naf2008 import DEFAULT_RESULTS, is_holdout

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    cov = sub.add_parser("coverage", help="couverture des paires mises de côté")
    cov.add_argument("--fiches", default=DEFAULT_FICHES)
    cov.add_argument("--results", default=DEFAULT_RESULTS)
    cov.add_argument("--output-dir", default="data/guidelines/naf2008")
    cov.add_argument("--unit", choices=("fiche", "passage"), default="fiche")
    cov.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    index = GuidelineIndex.load(args.fiches)
    pairs = (
        pl.read_parquet(args.results)
        .select("libelle", "current_code", "expected_code", "expected_match")
        .filter(pl.col("libelle").map_elements(is_holdout, return_dtype=pl.Boolean))
    )
    df = coverage_pairs(index, pairs, unit=args.unit, k=args.k)
    os.makedirs(args.output_dir, exist_ok=True)
    df.write_parquet(os.path.join(args.output_dir, f"coverage_pairs_{args.unit}.parquet"))
    report = coverage_report(df, args.k, args.unit)
    with open(
        os.path.join(args.output_dir, f"coverage_{args.unit}.md"), "w", encoding="utf-8"
    ) as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
