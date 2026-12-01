"""Conventions de codage APE candidates, tirées des incohérences libellé / code / notice.

Le MatchVerifier lit les notes explicatives de la NAF rév. 2 et dit, pour chaque
libellé, quel code elles désignent. Quand ce code diffère de celui que l'annotateur a
retenu, il y a incohérence entre le libellé, le code et la notice. Prise une à une,
une incohérence ne dit pas grand-chose. Quand elle revient souvent sur le même couple
(code humain → code lu dans la notice), elle signale une règle que les annotateurs
appliquent et que les notes n'écrivent pas : une convention de codage.

Le « code lu dans la notice » est le code jugé quand le vérificateur l'accepte, son
code alternatif quand il le rejette. Trois cas d'incohérence en découlent :

- `faux_rejet` : production et annotateur d'accord, le vérificateur rejette. Deux
  sources contre la notice : c'est le signal le plus fort, surtout quand le code de
  production vient du moteur de règles (`AUTO`), qui encode déjà des conventions.
- `erreur_manquee` : l'annotateur corrige la production, le vérificateur ne voit pas
  d'erreur. L'annotateur seul contre la notice et la production.
- `alternative_divergente` : le vérificateur rejette à raison, mais propose un autre
  code que l'annotateur.

Une incohérence peut aussi venir d'une erreur d'annotation, d'une vraie ambiguïté de
la nomenclature ou d'une erreur de lecture du modèle. Deux indicateurs servent à les
séparer, avant tout appel au LLM :

- la **récurrence** (nombre de paires du couple) : une erreur d'annotation est
  isolée, une convention se répète ;
- l'**asymétrie** : si les annotateurs vont parfois de A vers B et parfois de B vers A
  là où la notice dit l'inverse, la frontière est floue (ambiguïté). Une convention
  ne va que dans un sens.

Protocole en trois sous-commandes :

1. `groups` : met de côté 30 % des libellés (tirage déterministe sur le libellé, cf.
   `is_holdout`) **avant toute analyse**, puis regroupe les incohérences du reste
   (« découverte ») par couple de codes. Sur la partie mise de côté, il ne fait que
   compter si chaque couple réapparaît : c'est un premier test de généralisation, qui
   ne coûte aucun appel au modèle. La mesure de l'apport des règles validées (rejouer
   le vérificateur avec les conventions ajoutées aux notices) se fera sur cette même
   partie, qu'aucune étape de rédaction n'a vue.
2. `draft` : pour chaque couple récurrent, un LLM lit les deux notices, les libellés
   incohérents avec la justification du vérificateur, et deux jeux de contraste
   (libellés du même code humain où la notice était d'accord ; libellés en sens
   inverse). Il rend un diagnostic et, s'il s'agit d'une convention, une règle
   candidate au format standard. Aucune règle n'est validée ici : c'est une
   proposition à soumettre à RIAS.
3. `report` : écrit le rapport agrégé (sans aucun libellé, secret statistique) et,
   en local seulement, la grille de revue pour RIAS avec les exemples.

Les sorties intermédiaires contiennent des libellés : elles restent sous
data/eval/conventions_naf2008/ (ignoré par git).

Usage :
    uv run -m src.evaluation.conventions_naf2008 groups
    uv run -m src.evaluation.conventions_naf2008 draft --concurrency 8
    uv run -m src.evaluation.conventions_naf2008 report
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
from typing import Literal

import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field, ValidationError

from src.evaluation.metrics import normalize_code
from src.utils import storage
from src.utils.logging import configure_logging

load_dotenv(override=True)
configure_logging()
logger = logging.getLogger(__name__)

RUN = "v0.0.1-46-gb753427/qwen3-6-35b-moe"
DEFAULT_RESULTS = f"data/eval/match_verifier_eval_naf2008/full/{RUN}/match_verifier_eval.parquet"
DEFAULT_PAIRS = "data/eval/naf2008/pairs_test_NAF2008.parquet"
DEFAULT_NOTICES = "s3://projet-ape/notices/Notices-NAF2008-FR.parquet"
DEFAULT_OUTPUT_DIR = "data/eval/conventions_naf2008"
DEFAULT_REPORT = "docs/eval/conventions_naf2008.md"

GROUPS_FILENAME = "groups.parquet"
PAIRS_FILENAME = "pairs_annotated.parquet"
DRAFTS_FILENAME = "drafts.checkpoint.jsonl"
REVIEW_FILENAME = "revue_rias.md"

# Part des libellés mise de côté. Le sel fige le tirage : le changer, c'est rebattre
# les cartes entre découverte et validation, donc invalider toute mesure déjà faite.
HOLDOUT_SHARE = 0.30
HOLDOUT_SALT = "graal-conventions-naf2008-v1"

# Un couple doit revenir au moins MIN_PAIRS fois en découverte pour être soumis au
# LLM. En dessous, une erreur d'annotation isolée et une convention ne se distinguent
# pas, et la règle rédigée ne s'appuierait que sur un ou deux exemples.
MIN_PAIRS = 5

# Le diagnostic du LLM ne suffit pas à retenir une convention : au premier passage il
# en voit dans 39 couples sur 41, y compris dans des couples qui vont dans les deux
# sens. Deux garde-fous tirés des données priment donc sur lui :
# - sous ASYMMETRY_MIN, le sens inverse est trop fréquent pour parler de pratique
#   constante : c'est une frontière que les annotateurs ne tranchent pas ;
# - un code lu contourné vers au moins HUB_MIN_CODES codes humains différents signale
#   des annotateurs en désaccord entre eux (ex. holdings), pas autant de conventions.
ASYMMETRY_MIN = 0.75
HUB_MIN_CODES = 3

STATUSES = {
    "convention": "Conventions candidates",
    "desaccord": "Désaccords entre annotateurs",
    "frontiere": "Frontières à trancher",
    "erreur_annotation": "Erreurs d'annotation probables",
    "erreur_lecture_modele": "Erreurs de lecture du vérificateur",
}

# Plafonds d'exemples par prompt. Au-delà de 25 incohérences le modèle n'apprend rien
# de plus sur la règle et paie en tokens ; les contrastes servent à délimiter la règle,
# quelques-uns suffisent.
MAX_INCOHERENT = 25
MAX_CONTRAST = 10

MAX_OUTPUT_TOKENS = 12000

INCOHERENCE_TYPES = ["faux_rejet", "erreur_manquee", "alternative_divergente"]
DIAGNOSTICS = ["convention", "ambiguite_notice", "erreur_annotation", "erreur_lecture_modele"]


def is_holdout(libelle: str) -> bool:
    """Le libellé est-il mis de côté ? Tirage sur le libellé, pas sur la paire : un même
    libellé codé deux fois ne doit pas se retrouver des deux côtés."""
    key = (HOLDOUT_SALT + " ".join(libelle.lower().split())).encode()
    return int(hashlib.sha256(key).hexdigest()[:8], 16) / 0x100000000 < HOLDOUT_SHARE


def annotate(results: pl.DataFrame, pairs: pl.DataFrame, final_codes: set[str]) -> pl.DataFrame:
    """Une ligne par paire vérifiée, avec code lu dans la notice, type d'incohérence,
    mode de production et partition découverte / mise de côté."""
    norm = lambda c: pl.col(c).map_elements(normalize_code, return_dtype=pl.String)  # noqa: E731
    mode = (
        pairs.select(
            pl.col("libelle"),
            norm("apet_finale").alias("cur"),
            norm("apet_manual").alias("hum"),
            "mode_calcul_ape",
        )
        .group_by("libelle", "cur", "hum", "mode_calcul_ape")
        .len()
        .sort(["len", "mode_calcul_ape"], descending=[True, False])
        .unique(["libelle", "cur", "hum"], keep="first", maintain_order=True)
        .drop("len")
    )
    df = (
        results.with_columns(
            norm("current_code").alias("cur"),
            norm("expected_code").alias("hum"),
            norm("match_verifier_alternative_code").alias("alt"),
            pl.col("match_verifier_verdict").alias("accepte"),
        )
        .with_columns(
            pl.when(pl.col("accepte")).then(pl.col("cur")).otherwise(pl.col("alt")).alias("lu")
        )
        .join(mode, on=["libelle", "cur", "hum"], how="left")
    )
    df = df.with_columns(
        pl.col("lu").is_in(list(final_codes)).alias("lu_valide"),
        pl.col("libelle").map_elements(is_holdout, return_dtype=pl.Boolean).alias("holdout"),
        pl.when(pl.col("lu") == pl.col("hum"))
        .then(None)
        .when(pl.col("cur") == pl.col("hum"))
        .then(pl.lit("faux_rejet"))
        .when(pl.col("accepte"))
        .then(pl.lit("erreur_manquee"))
        .otherwise(pl.lit("alternative_divergente"))
        .alias("incoherence"),
    )
    return df.select(
        "libelle",
        "cur",
        "hum",
        "alt",
        "lu",
        "lu_valide",
        "accepte",
        "mode_calcul_ape",
        "incoherence",
        "holdout",
        "n_rows",
        pl.col("match_verifier_explanation").alias("explication"),
    )


def build_groups(df: pl.DataFrame, min_pairs: int = MIN_PAIRS) -> pl.DataFrame:
    """Couples (code humain → code lu) récurrents en découverte, avec leurs indicateurs.

    - `n` : incohérences du couple en découverte ; `n_holdout` : sur la partie mise de
      côté, et `n_holdout_attendu` ce qu'on attendrait si la fréquence se maintenait ;
    - `n_inverse` : paires en sens inverse (humain = code lu ici, notice = code humain
      ici) ; `asymetrie` = n / (n + n_inverse) ;
    - `part_du_code` : part des paires découverte de ce code humain qui partent vers
      ce code lu. Une convention qui concerne la moitié des SCI pèse plus qu'une
      incohérence sur un code très fréquent ;
    - `n_auto_accord` : faux rejets dont le code de production vient du moteur de
      règles. Le moteur, l'annotateur et la notice : deux contre un, et le moteur
      encode explicitement des conventions.
    """
    inc = df.filter(pl.col("incoherence").is_not_null() & pl.col("lu_valide"))
    disc = df.filter(~pl.col("holdout"))
    disc_inc = inc.filter(~pl.col("holdout"))
    share = df["holdout"].mean()
    keys = ["hum", "lu"]

    counts = disc_inc.group_by(keys).agg(
        pl.len().alias("n"),
        pl.col("libelle").n_unique().alias("n_libelles"),
        *[(pl.col("incoherence") == t).sum().alias(f"n_{t}") for t in INCOHERENCE_TYPES],
        ((pl.col("incoherence") == "faux_rejet") & (pl.col("mode_calcul_ape") == "AUTO"))
        .sum()
        .alias("n_auto_accord"),
    )
    inverse = disc_inc.group_by(keys).len().rename({"hum": "lu", "lu": "hum", "len": "n_inverse"})
    per_code = disc.group_by("hum").len().rename({"len": "n_code"})
    holdout = inc.filter(pl.col("holdout")).group_by(keys).len().rename({"len": "n_holdout"})

    return (
        counts.filter(pl.col("n") >= min_pairs)
        .join(inverse, on=keys, how="left")
        .join(per_code, on="hum", how="left")
        .join(holdout, on=keys, how="left")
        .with_columns(pl.col("n_inverse", "n_holdout").fill_null(0))
        .with_columns(
            (pl.col("n") / (pl.col("n") + pl.col("n_inverse"))).alias("asymetrie"),
            (pl.col("n") / pl.col("n_code")).alias("part_du_code"),
            (pl.col("n") * share / (1 - share)).alias("n_holdout_attendu"),
        )
        .sort(["n", "hum", "lu"], descending=[True, False, False])
        .with_row_index("groupe", offset=1)
    )


# --------------------------------------------------------------------------- LLM


class ConventionCandidate(BaseModel):
    """Ce que le modèle rend pour un couple. L'analyse vient en tête : le diagnostic et
    la règle doivent en découler, pas l'inverse."""

    analyse: str = Field(
        description="En 150 mots maximum : ce qui réunit les libellés incohérents, ce qui "
        "les distingue des libellés de contraste, et ce que disent les deux notices."
    )
    diagnostic: Literal[
        "convention", "ambiguite_notice", "erreur_annotation", "erreur_lecture_modele"
    ] = Field(
        description="convention : les annotateurs font le même choix de façon constante, "
        "sur un critère identifiable dans le libellé — y compris si ce choix contredit la "
        "notice (cf. `contredit_notice`). ambiguite_notice : les notices permettent les deux "
        "codes et les annotateurs ne tranchent pas de façon constante (contrastes "
        "contradictoires, sens inverse fréquent). erreur_annotation : choix isolés ou "
        "incohérents entre eux, contraires à une notice claire. erreur_lecture_modele : la "
        "notice justifie en fait le code humain et le vérificateur l'a mal lue."
    )
    contredit_notice: bool = Field(
        description="Si diagnostic = convention : true si la pratique va contre ce que la "
        "notice dit explicitement (à confirmer ou à corriger par RIAS), false si elle tranche "
        "un point que la notice laisse ouvert (elle la complète). false sinon."
    )
    regle: str = Field(
        description="Si diagnostic = convention : la règle telle que les annotateurs "
        "l'appliquent, écrite comme une consigne de codage, sous la forme exacte « Un libellé "
        "qui [critère observable dans le libellé] se code en [code humain], et non en [code "
        "lu][, sauf si ...]. » Elle décrit ce que font les annotateurs, sans juger s'ils ont "
        "raison. Générique : ne cite aucun libellé ni aucun nom propre. Sinon : chaîne vide."
    )
    criteres: list[str] = Field(
        description="Les mots ou indices du libellé qui déclenchent la règle (vide si pas de "
        "convention)."
    )
    exemples: list[int] = Field(description="Numéros des libellés incohérents que la règle couvre.")
    contre_exemples: list[int] = Field(
        description="Numéros des libellés de contraste qui montrent où la règle s'arrête."
    )
    question_rias: str = Field(
        description="Une question fermée, propre à ce couple, à laquelle un expert RIAS peut "
        "répondre par oui ou non, et qui nomme les deux codes et le critère. Exemple de "
        "forme : « Un [type d'unité] qui [critère] doit-il être codé en [code A] plutôt "
        "qu'en [code B] ? ». Jamais de question générale sur l'existence d'une convention."
    )


INSTRUCTIONS = """Tu es expert de la nomenclature NAF rév. 2 et des pratiques de codage APE de l'Insee.

On te présente des libellés d'activité pour lesquels l'annotateur humain a retenu un code
(le « code humain ») alors qu'un vérificateur automatique, qui ne connaît que les notes
explicatives officielles, lit dans ces notes un autre code (le « code lu »). Ton travail est
de dire pourquoi, et en particulier si les annotateurs appliquent une convention de codage
que les notes explicatives n'écrivent pas.

Sois exigeant : une convention suppose que les annotateurs fassent le même choix de façon
constante, sur un critère identifiable dans le libellé. Les libellés de contraste servent à
le vérifier : s'ils montrent les annotateurs suivre la notice dans des cas semblables, ou
aller dans le sens inverse, il s'agit plutôt d'une ambiguïté ou d'erreurs. Le vérificateur
peut aussi s'être trompé : relis les notices toi-même avant de lui donner raison.

Réponds uniquement par un objet JSON dont les champs sont, dans cet ordre :
{fields}"""


# vLLM se sert du schéma JSON pour contraindre le décodage mais ne le montre pas au
# modèle : sans cette recopie, les descriptions des champs (format de la règle, forme
# de la question RIAS) restent lettre morte — ce qu'a montré le premier essai.
INSTRUCTIONS = INSTRUCTIONS.format(
    fields="\n".join(
        f"- `{name}` : {f.description}" for name, f in ConventionCandidate.model_fields.items()
    )
)


def coverage(candidate: dict, index: dict) -> float:
    """Part des libellés incohérents présentés que la règle déclare couvrir. Calculée ici
    plutôt que demandée au modèle, qui ne sait pas compter ses propres exemples."""
    incoherent = {int(i) for i, v in index.items() if v["role"] == "incoherent"}
    if not incoherent:
        return 0.0
    return len(incoherent & set(candidate["exemples"])) / len(incoherent)


def status(diagnostic: str, asymetrie: float, lu: str, hubs: set[str]) -> str:
    """Statut final d'un couple : le diagnostic du LLM, corrigé par les garde-fous tirés
    des données (cf. ASYMMETRY_MIN, HUB_MIN_CODES)."""
    if diagnostic in ("erreur_annotation", "erreur_lecture_modele"):
        return diagnostic
    if lu in hubs:
        return "desaccord"
    if diagnostic == "ambiguite_notice" or asymetrie < ASYMMETRY_MIN:
        return "frontiere"
    return "convention"


def hub_codes(groups: pl.DataFrame) -> set[str]:
    """Codes lus que les annotateurs contournent vers au moins HUB_MIN_CODES codes."""
    counts = groups.group_by("lu").agg(pl.col("hum").n_unique().alias("k"))
    return set(counts.filter(pl.col("k") >= HUB_MIN_CODES)["lu"])


def _clean_rule(rule: str) -> str:
    """Retire les crochets du gabarit que le modèle laisse parfois dans la règle."""
    return rule.replace("[", "").replace("]", "").replace("|", "/").strip()


def _notice(notices: dict, code: str) -> str:
    n = notices.get(code)
    if n is None:
        return f"{code} : notice introuvable"
    return f"{n['CODE']} — {n['NAME']}\n{n['text_content'] or ''}".strip()


def _line(i: int, row: dict, with_explication: bool) -> str:
    prod = f"production {row['cur']} ({row['mode_calcul_ape'] or '?'})"
    s = f"{i}. « {row['libelle']} » — humain {row['hum']}, {prod}"
    if with_explication:
        s += f", type {row['incoherence']}\n   Vérificateur : {row['explication']}"
    return s


def build_prompt(group: dict, df: pl.DataFrame, notices: dict) -> tuple[str, dict]:
    """Prompt d'un couple, et la table numéro → (libellé, rôle) pour relire la réponse."""
    hum, lu = group["hum"], group["lu"]
    disc = df.filter(~pl.col("holdout"))
    order = ["libelle", "cur"]
    incoherent = (
        disc.filter((pl.col("hum") == hum) & (pl.col("lu") == lu)).sort(order).head(MAX_INCOHERENT)
    )
    concordant = (
        disc.filter((pl.col("hum") == hum) & (pl.col("lu") == hum)).sort(order).head(MAX_CONTRAST)
    )
    inverse = (
        disc.filter((pl.col("hum") == lu) & (pl.col("lu") == hum)).sort(order).head(MAX_CONTRAST)
    )
    index, lines, i = {}, {"incoherent": [], "concordant": [], "inverse": []}, 0
    for role, frame, expl in [
        ("incoherent", incoherent, True),
        ("concordant", concordant, False),
        ("inverse", inverse, True),
    ]:
        for row in frame.iter_rows(named=True):
            i += 1
            index[i] = {"libelle": row["libelle"], "role": role}
            lines[role].append(_line(i, row, expl))

    prompt = f"""## Couple étudié
Code humain : {_notice(notices, hum)}

Code lu dans la notice par le vérificateur : {_notice(notices, lu)}

## Chiffres (partie découverte)
- {group["n"]} paires où l'annotateur a retenu {hum} et le vérificateur lit {lu}
  (faux rejets : {group["n_faux_rejet"]}, dont {group["n_auto_accord"]} où le moteur de règles
  de production avait déjà codé {hum} ; erreurs manquées : {group["n_erreur_manquee"]} ;
  alternatives divergentes : {group["n_alternative_divergente"]}).
- Cela représente {group["part_du_code"]:.0%} des {group["n_code"]} paires codées {hum} par
  les annotateurs.
- Sens inverse (annotateur {lu}, vérificateur {hum}) : {group["n_inverse"]} paires.

## Libellés incohérents (annotateur {hum}, vérificateur {lu})
{chr(10).join(lines["incoherent"])}

## Contraste 1 : libellés codés {hum} par l'annotateur, où le vérificateur est d'accord
{chr(10).join(lines["concordant"]) or "(aucun)"}

## Contraste 2 : sens inverse (annotateur {lu}, vérificateur {hum})
{chr(10).join(lines["inverse"]) or "(aucun)"}
"""
    return prompt, index


async def draft_one(client, model, sem, group, df, notices, out_path, lock):
    prompt, index = build_prompt(group, df, notices)
    schema = ConventionCandidate.model_json_schema()
    async with sem:
        for attempt in range(2):
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": INSTRUCTIONS},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_tokens=MAX_OUTPUT_TOKENS,
                    # Raisonnement activé : comparer deux notices et une quarantaine de
                    # libellés ne tient pas dans le seul champ `analyse` (cf.
                    # MatchVerifier.get_model_settings pour le même choix).
                    extra_body={"chat_template_kwargs": {"enable_thinking": True}},
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"name": "ConventionCandidate", "schema": schema},
                    },
                )
                content = resp.choices[0].message.content or ""
                cand = ConventionCandidate.model_validate_json(content)
                break
            except (ValidationError, json.JSONDecodeError) as e:
                logger.warning(f"groupe {group['groupe']} : réponse invalide ({attempt + 1}/2) {e}")
                cand = None
    record = {
        "groupe": group["groupe"],
        "hum": group["hum"],
        "lu": group["lu"],
        "candidat": cand.model_dump() if cand else None,
        "index": index,
    }
    async with lock:
        with open(out_path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info(
        f"groupe {group['groupe']} {group['hum']}→{group['lu']} : "
        f"{cand.diagnostic if cand else 'ÉCHEC'}"
    )


def load_notices(path: str) -> dict:
    with storage.open_path(path, "rb") as f:
        n = pl.read_parquet(f)
    # Clé = code normalisé, pas ID : une classe à sous-classe unique a l'ID `6420`
    # mais le code `64.20Z` (cf. naf2008_notices).
    return {normalize_code(r["CODE"]): r for r in n.iter_rows(named=True)}


def load_drafts(path: str) -> dict[int, dict]:
    if not os.path.exists(path):
        return {}
    drafts = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["candidat"] is not None:
                drafts[r["groupe"]] = r
    return drafts


# ------------------------------------------------------------------------ commandes


def cmd_groups(args):
    notices = load_notices(args.notices)
    finals = {k for k, v in notices.items() if str(v["FINAL"]) == "1"}
    df = annotate(pl.read_parquet(args.results), pl.read_parquet(args.pairs), finals)
    groups = build_groups(df, args.min_pairs)
    os.makedirs(args.output_dir, exist_ok=True)
    df.write_parquet(os.path.join(args.output_dir, PAIRS_FILENAME))
    groups.write_parquet(os.path.join(args.output_dir, GROUPS_FILENAME))
    inc = df.filter(pl.col("incoherence").is_not_null())
    logger.info(
        f"{df.height} paires, {inc.height} incohérences ({inc['holdout'].sum()} mises de côté), "
        f"{groups.height} couples récurrents couvrant {groups['n'].sum()} incohérences de découverte"
    )


async def cmd_draft(args):
    df = pl.read_parquet(os.path.join(args.output_dir, PAIRS_FILENAME))
    groups = pl.read_parquet(os.path.join(args.output_dir, GROUPS_FILENAME))
    notices = load_notices(args.notices)
    out_path = os.path.join(args.output_dir, DRAFTS_FILENAME)
    done = load_drafts(out_path)
    todo = [g for g in groups.iter_rows(named=True) if g["groupe"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    logger.info(f"{len(done)} couples déjà rédigés, {len(todo)} à faire")
    client = AsyncOpenAI(
        base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"], timeout=600
    )
    sem, lock = asyncio.Semaphore(args.concurrency), asyncio.Lock()
    await asyncio.gather(
        *[
            draft_one(client, os.environ["GENERATION_MODEL"], sem, g, df, notices, out_path, lock)
            for g in todo
        ]
    )


def _fmt_pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def cmd_report(args):
    df = pl.read_parquet(os.path.join(args.output_dir, PAIRS_FILENAME))
    groups = pl.read_parquet(os.path.join(args.output_dir, GROUPS_FILENAME))
    drafts = load_drafts(os.path.join(args.output_dir, DRAFTS_FILENAME))
    notices = load_notices(args.notices)
    name = lambda c: notices[c]["NAME"] if c in notices else "?"  # noqa: E731

    diag = {g: d["candidat"]["diagnostic"] for g, d in drafts.items()}
    groups = groups.with_columns(
        pl.col("groupe")
        .replace_strict(diag, default=None, return_dtype=pl.String)
        .alias("diagnostic")
    )
    inc = df.filter(pl.col("incoherence").is_not_null())
    disc_inc = inc.filter(~pl.col("holdout"))
    replicated = groups.filter(pl.col("n_holdout") > 0)
    ratio = groups["n_holdout"].sum() / groups["n_holdout_attendu"].sum()

    hubs = hub_codes(groups)
    groups = groups.with_columns(
        pl.struct("diagnostic", "asymetrie", "lu")
        .map_elements(
            lambda r: (
                status(r["diagnostic"], r["asymetrie"], r["lu"], hubs) if r["diagnostic"] else None
            ),
            return_dtype=pl.String,
        )
        .alias("statut")
    )
    by_status = (
        groups.group_by("statut")
        .agg(pl.len().alias("couples"), pl.col("n").sum().alias("incoherences"))
        .sort("incoherences", descending=True)
    )
    lines = [
        "# Conventions de codage APE candidates (NAF rév. 2)",
        "",
        f"Incohérences libellé / code / notice relevées par le MatchVerifier (`{RUN}`), "
        "regroupées par couple (code humain → code lu dans la notice), puis diagnostiquées "
        "par LLM. Méthode : cf. `src.evaluation.conventions_naf2008`. **Aucune règle de ce "
        "rapport n'est validée** : ce sont des candidates à soumettre à RIAS.",
        "",
        "## Population",
        "",
        f"- {df.height} paires vérifiées ; {inc.height} incohérences ({inc.height / df.height:.1%}), "
        "c'est-à-dire des paires où le code lu dans la notice diffère du code humain.",
        f"- {df['holdout'].sum()} paires ({df['holdout'].mean():.0%}) mises de côté avant analyse ; "
        f"{disc_inc.height} incohérences en découverte.",
        "",
        "| Type d'incohérence | Découverte |",
        "|---|---|",
        *[f"| {t} | {(disc_inc['incoherence'] == t).sum()} |" for t in INCOHERENCE_TYPES],
        "",
        "## Couples récurrents",
        "",
        f"- {groups.height} couples reviennent au moins {args.min_pairs} fois en découverte ; ils "
        f"couvrent {groups['n'].sum()} incohérences ({groups['n'].sum() / disc_inc.height:.0%}).",
        f"- **Généralisation** : {replicated.height} de ces couples ({replicated.height / groups.height:.0%}) "
        f"réapparaissent dans la partie mise de côté, avec {ratio:.0%} du volume attendu si la "
        "fréquence se maintenait.",
        "",
        "## Statut des couples",
        "",
        f"Le LLM a diagnostiqué {len(drafts)} couples sur {groups.height}. Son diagnostic est "
        f"corrigé par deux garde-fous tirés des données : un couple dont l'asymétrie est "
        f"inférieure à {ASYMMETRY_MIN:.0%} (sens inverse fréquent) est une frontière à trancher, "
        f"et un code lu que les annotateurs remplacent par au moins {HUB_MIN_CODES} codes "
        "différents signale un désaccord entre annotateurs.",
        "",
        "| Statut | Couples | Incohérences couvertes |",
        "|---|---|---|",
        *[
            f"| {STATUSES.get(r['statut'], 'non diagnostiqué')} | {r['couples']} "
            f"| {r['incoherences']} |"
            for r in by_status.iter_rows(named=True)
        ],
        "",
        "Colonnes des tableaux : *Part du code* = part des paires de ce code humain concernées ; "
        "*Asymétrie* = part des incohérences du couple dans ce sens plutôt qu'en sens inverse "
        "(100 % = jamais l'inverse) ; *Moteur* = faux rejets où le moteur de règles de "
        "production avait déjà codé le code humain ; *Mis de côté* = incohérences observées / "
        "attendues dans la partie mise de côté ; *Couverture* = part des libellés présentés "
        "que la règle couvre.",
    ]

    def table(frame: pl.DataFrame) -> list[str]:
        out = [
            "",
            "| # | Code humain | Code lu | Paires | Part du code | Asymétrie | Moteur "
            "| Mis de côté | Contredit la notice | Règle candidate | Couverture |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for g in frame.iter_rows(named=True):
            d = drafts[g["groupe"]]
            c = d["candidat"]
            out.append(
                f"| {g['groupe']} | {g['hum']} {name(g['hum'])} | {g['lu']} {name(g['lu'])} "
                f"| {g['n']} | {_fmt_pct(g['part_du_code'])} | {_fmt_pct(g['asymetrie'])} "
                f"| {g['n_auto_accord']} | {g['n_holdout']} / {g['n_holdout_attendu']:.1f} "
                f"| {'oui' if c['contredit_notice'] else 'non'} "
                f"| {_clean_rule(c['regle']) or '—'} | {_fmt_pct(coverage(c, d['index']))} |"
            )
        return out

    intros = {
        "convention": "Pratique constante, dans un seul sens, sur un critère du libellé. À faire "
        "valider : RIAS confirme la règle (elle entre dans la base) ou la rejette (c'est alors "
        "une erreur d'annotation récurrente, à corriger dans les consignes).",
        "desaccord": "La notice désigne un code ; les annotateurs en retiennent plusieurs "
        "autres selon les cas. Chaque couple pris seul ressemble à une convention, mais "
        "ensemble ils se contredisent : RIAS doit dire quel code retenir.",
        "frontiere": "Les annotateurs vont dans les deux sens : la frontière entre les deux "
        "codes n'est pas tranchée. C'est une ambiguïté à arbitrer, pas une convention.",
        "erreur_annotation": "Choix isolés, contraires à une notice claire.",
        "erreur_lecture_modele": "La notice justifie le code humain ; le vérificateur l'a "
        "mal lue. Rien à demander à RIAS.",
    }
    for key, title in STATUSES.items():
        frame = groups.filter(pl.col("statut") == key)
        if frame.is_empty():
            continue
        lines += ["", f"## {title}", "", intros[key]]
        if key == "desaccord":
            lines += [
                "",
                "| Code lu | Paires | Codes retenus par les annotateurs |",
                "|---|---|---|",
                *[
                    f"| {h['lu']} {name(h['lu'])} | {h['paires']} | {h['codes_humains']} |"
                    for h in frame.group_by("lu")
                    .agg(
                        pl.col("n").sum().alias("paires"),
                        pl.col("hum").sort().str.join(", ").alias("codes_humains"),
                    )
                    .sort("paires", descending=True)
                    .iter_rows(named=True)
                ],
            ]
        lines += table(frame)
    lines += [
        "",
        "_Version agrégée, sans aucun libellé (données soumises au secret statistique). "
        f"La grille de revue avec exemples est produite en local ({REVIEW_FILENAME})._",
        "",
    ]
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w") as f:
        f.write("\n".join(lines))

    # Grille de revue RIAS : avec libellés, locale uniquement.
    review = [
        "# Revue des conventions candidates — NAF rév. 2",
        "",
        "**Contient des libellés : ne pas diffuser hors de l'équipe.**",
        "",
    ]
    for g in groups.filter(pl.col("diagnostic").is_not_null()).iter_rows(named=True):
        d = drafts[g["groupe"]]
        c, index = d["candidat"], {int(k): v for k, v in d["index"].items()}
        review += [
            f"## {g['groupe']}. {g['hum']} ({name(g['hum'])}) ← notice : {g['lu']} ({name(g['lu'])})",
            "",
            f"Statut : **{STATUSES[g['statut']]}** (diagnostic LLM : {c['diagnostic']}"
            f"{', contredit la notice' if c['contredit_notice'] else ''})"
            f" · {g['n']} paires · asymétrie "
            f"{_fmt_pct(g['asymetrie'])} · couverture {_fmt_pct(coverage(c, d['index']))}",
            "",
            f"**Règle candidate** : {_clean_rule(c['regle']) or '—'}",
            "",
            f"Critères : {', '.join(c['criteres']) or '—'}",
            "",
            f"Analyse : {c['analyse']}",
            "",
            "Exemples :",
            *[f"- « {index[i]['libelle']} »" for i in c["exemples"] if i in index],
            "",
            "Contre-exemples :",
            *[
                f"- « {index[i]['libelle']} » ({index[i]['role']})"
                for i in c["contre_exemples"]
                if i in index
            ],
            "",
            f"**Question RIAS** : {c['question_rias']}",
            "",
            "Décision : ☐ acceptée ☐ modifiée ☐ rejetée — commentaire :",
            "",
        ]
    with open(os.path.join(args.output_dir, REVIEW_FILENAME), "w") as f:
        f.write("\n".join(review))
    logger.info(f"rapport : {args.report} ; grille de revue : {args.output_dir}/{REVIEW_FILENAME}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("command", choices=["groups", "draft", "report"])
    p.add_argument("--results", default=DEFAULT_RESULTS)
    p.add_argument("--pairs", default=DEFAULT_PAIRS)
    p.add_argument("--notices", default=DEFAULT_NOTICES)
    p.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--report", default=DEFAULT_REPORT)
    p.add_argument("--min-pairs", type=int, default=MIN_PAIRS)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="draft : nombre max de couples")
    args = p.parse_args()
    if args.command == "groups":
        cmd_groups(args)
    elif args.command == "draft":
        asyncio.run(cmd_draft(args))
    else:
        cmd_report(args)


if __name__ == "__main__":
    main()
