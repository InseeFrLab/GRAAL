"""Typologie des erreurs de l'agent, pour l'explorateur d'erreurs.

Exporte aussi toutes les liasses en version compacte (`rows` : run, label, nombre
d'annotateurs d'accord, annotations, réponse de l'agent, réponse de la prod) pour que
la page recalcule l'exactitude par sous-échantillon.

Lit les prédictions d'un ou plusieurs runs (avec leur comparaison à la prod,
`predictions_prod.jsonl` si elle existe) et écrit un JSON : une ligne par erreur de
l'agent, avec une typologie principale exclusive et des facettes de filtre.

Typologie principale (règles appliquées dans l'ordre, la première qui s'applique gagne) :
  anomalie      exécution anormale : aucun appel d'outil, repli, plus de 50 appels
  desaccord     la réponse est le code d'un autre annotateur que le label retenu
  nuance        même classe (4 premiers caractères), autre sous-classe
  approche      notice du bon code jamais lue, mais l'agent a exploré sa division
  mauvaise_branche  notice du bon code jamais lue, et rien consulté dans sa division
  lu_ecarte     l'agent a consulté la notice du bon code, puis en a retenu un autre

Usage :
    python eval/error_typology.py --run triple=eval/results/triple_nothink \
        --run double=eval/results/double --out errors.json
"""

import argparse
import json
import re
from pathlib import Path

SUMMARY = Path(__file__).resolve().parent.parent / "data" / "nace_summary.txt"


def norm(code: str | None) -> str:
    return (code or "").replace(".", "").strip().upper()


def load_labels() -> tuple[dict, dict]:
    """Libellés de tous les niveaux et section de chaque division, depuis le résumé."""
    labels, section_of, section = {}, {}, None
    for line in SUMMARY.read_text().splitlines():
        m = re.match(r"\s*([A-Z]|\d{2}(?:\.\d{1,2}[A-Z]?)?)\s+-\s+(.*)", line)
        if not m:
            continue
        code, name = m.groups()
        if len(code) == 1:
            section = code
        else:
            labels[norm(code)] = name.strip()
            section_of.setdefault(code[:2], section)
        labels.setdefault(code, name.strip())
    return labels, section_of


def depth(gold: str, pred: str, section_of: dict) -> str:
    if not pred:
        return "aucune"
    if gold[:4] == pred[:4]:
        return "sous-classe"
    if gold[:3] == pred[:3]:
        return "classe"
    if gold[:2] == pred[:2]:
        return "groupe"
    if section_of.get(gold[:2]) == section_of.get(pred[:2]):
        return "division"
    return "section"


def consulted(tools: list[dict]) -> list[str]:
    out = []
    for t in tools or []:
        try:
            args = json.loads(t.get("arguments") or "{}")
        except json.JSONDecodeError:
            continue
        codes = args.get("code") or args.get("codes") or []
        for c in codes if isinstance(codes, list) else [codes]:
            c = norm(str(c))
            if c and c not in out:
                out.append(c)
    return out


def patterns(gold: str, pred: str, labels: dict, section_of: dict) -> list[str]:
    tags = []
    pair = {gold[:2], pred[:2]}
    if pair == {"46", "47"}:
        tags.append("gros / détail")
    sec = {section_of.get(gold[:2]), section_of.get(pred[:2])}
    if "C" in sec and "G" in sec:
        tags.append("fabrication / commerce")
    if re.search(r"n\.c\.a\.|toutes les autres", labels.get(gold, ""), re.I):
        tags.append("bon code résiduel")
    if re.search(r"n\.c\.a\.|toutes les autres", labels.get(pred, ""), re.I):
        tags.append("réponse résiduelle")
    if re.search(r"soutien", labels.get(gold, ""), re.I) and not re.search(
        r"soutien", labels.get(pred, ""), re.I
    ):
        tags.append("soutien pris pour l'activité soutenue")
    return tags


def build(runs: dict[str, Path]) -> dict:
    labels, section_of = load_labels()
    errors, totals, all_rows = [], {}, []
    for name, d in runs.items():
        prod_file = d / "predictions_prod.jsonl"
        rows = [
            json.loads(line)
            for line in open(prod_file if prod_file.exists() else d / "predictions.jsonl")
        ]
        totals[name] = {
            "n": len(rows),
            "agent_ok": sum(r["correct"] for r in rows),
            "prod_ok": sum(norm(r.get("prod_pred")) == r["gold"] for r in rows),
        }
        for r in rows:
            all_rows.append(
                [
                    name,
                    r["gold"],
                    r["n_agree"],
                    [norm(a) for a in r["annotations"]],
                    norm(r.get("pred")),
                    norm(r.get("prod_pred")),
                ]
            )
        for i, r in enumerate(rows):
            if r["correct"]:
                continue
            gold, pred = r["gold"], norm(r.get("pred"))
            annots = [norm(a) for a in r["annotations"]]
            seen = consulted(r.get("tools"))
            searches = [t for t in r.get("tools") or [] if t.get("name") == "search_notices"]
            terms = []
            for t in searches:
                try:
                    terms += json.loads(t.get("arguments") or "{}").get("terms", [])
                except json.JSONDecodeError:
                    pass
            hits = {norm(h) for t in searches for h in t.get("hits", [])}
            prod = norm(r.get("prod_pred"))
            n_calls = r.get("n_tool_calls") or 0
            if not pred or n_calls == 0 or r.get("fallback") or n_calls > 50:
                typ = "anomalie"
            elif pred in annots:
                typ = "desaccord"
            elif gold[:4] == pred[:4]:
                typ = "nuance"
            elif gold not in seen and any(c[:2] == gold[:2] for c in seen):
                typ = "approche"
            elif gold not in seen:
                typ = "mauvaise_branche"
            else:
                typ = "lu_ecarte"
            errors.append(
                {
                    "id": f"{name}-{i}",
                    "set": name,
                    "text": r["text"],
                    "gold": gold,
                    "pred": pred,
                    "annotations": annots,
                    "n_agree": r["n_agree"],
                    "source": r["source"],
                    "type": typ,
                    "depth": depth(gold, pred, section_of),
                    "patterns": patterns(gold, pred, labels, section_of),
                    "read_gold": gold in seen,
                    "read_pred": pred in seen,
                    "search_terms": list(dict.fromkeys(terms))[:12],
                    "gold_hit": (gold in hits) if searches else None,
                    "seen": seen[:40],
                    "n_seen": len(seen),
                    "n_calls": n_calls,
                    "unknown_calls": sum(bool(t.get("unknown_code")) for t in r.get("tools") or []),
                    "explanation": r.get("explanation") or "",
                    "seconds": r.get("duration_s"),
                    "prod": prod or None,
                    "prod_conf": r.get("prod_confidence"),
                    "prod_status": None
                    if not prod
                    else (
                        "juste"
                        if prod == gold
                        else "même erreur"
                        if prod == pred
                        else "autre erreur"
                    ),
                }
            )
    codes = {c for e in errors for c in [e["gold"], e["pred"], e["prod"], *e["annotations"]] if c}
    codes |= {c for r in all_rows for c in [r[1], r[4], r[5]] if c}
    return {
        "totals": totals,
        "rows": all_rows,
        "labels": {c: labels.get(c, "") for c in sorted(codes)},
        "errors": errors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--run", action="append", required=True, help="nom=dossier du run")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    data = build({k: Path(v) for k, v in (s.split("=", 1) for s in a.run)})
    Path(a.out).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{len(data['errors'])} erreurs → {a.out}")
