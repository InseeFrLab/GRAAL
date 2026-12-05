"""Vérificateur en cascade : le mode `json` partout, le mode `explore` sur les cas
où il faut lire.

`json` coûte un appel (~4 s) ; `explore` avec consignes et skills en coûte deux à trois
(~8 s), mais c'est lui qui suit les conventions de codage (cf.
docs/eval/fiches_consignes_naf2008.md, section 000). Son gain se concentre sur les
rejets de `json` (rejets à tort, alternative proposée) : la cascade ne paie `explore`
que là.

Déclencheurs (`trigger`) :

- `rejet` : `json` rejette le code ;
- `serre` : `json` rejette, ou accepte avec un écart de scores (code jugé contre
  alternative) inférieur à ALTERNATIVE_WINS_MARGIN, c'est-à-dire un verdict qui aurait
  pu basculer.

Le verdict rendu est celui d'`explore` quand il est appelé, celui de `json` sinon ;
`escalated` dit lequel.
"""

from __future__ import annotations

from src.agents.closers.match_verifier import (
    ALTERNATIVE_WINS_MARGIN,
    MatchVerificationInput,
    MatchVerificationResult,
    MatchVerifier,
)

CASCADE_TRIGGERS: tuple[str, ...] = ("rejet", "serre")


def should_escalate(trigger: str, is_match: bool, match_score: int, alternative_score: int) -> bool:
    if trigger == "rejet":
        return not is_match
    if trigger == "serre":
        return (not is_match) or (match_score - alternative_score) < ALTERNATIVE_WINS_MARGIN
    raise ValueError(f"déclencheur inconnu : {trigger!r} (attendu : {', '.join(CASCADE_TRIGGERS)})")


class CascadeVerifier:
    """Même interface d'appel que MatchVerifier : `await verifier(input)`."""

    mode = "cascade"

    def __init__(self, fast: MatchVerifier, slow: MatchVerifier, trigger: str = "rejet"):
        should_escalate(trigger, True, 0, 0)  # valide le déclencheur
        self.fast = fast
        self.slow = slow
        self.trigger = trigger
        # Lus par l'évaluation (empreinte du prompt, consignes montrées).
        self.guidelines = fast.guidelines
        self.skills = slow.skills

    def build_prompt(self, *args, **kwargs) -> str:
        return self.fast.build_prompt(*args, **kwargs)

    def get_instructions(self) -> str:
        return (
            f"cascade:{self.trigger}\n{self.fast.get_instructions()}\n"
            f"{self.slow.get_instructions()}"
        )

    def get_output_type(self):
        return self.fast.get_output_type()

    async def __call__(self, inp: MatchVerificationInput) -> MatchVerificationResult:
        first = await self.fast(inp)
        if not should_escalate(
            self.trigger, first.is_match, first.match_score, first.alternative_score
        ):
            first.escalated = False
            return first
        second = await self.slow(inp)
        second.escalated = True
        return second
