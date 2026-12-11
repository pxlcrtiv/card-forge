"""One module owns the path from config facts to a finished model card.

Callers hand over a config dict plus author metadata; fact building, the
parameter estimate, checklist scoring, markdown rendering and the JSON
payload all stay behind this interface. Config loading (a local file or a
live Hub fetch) remains the caller's adapter at this seam.
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import Basis, estimate, facts_from, render_card, score_checklist


@dataclass(frozen=True)
class CardResult:
    """A finished card: its facts, score, markdown and JSON representation."""

    name: str
    model_type: str | None
    architectures: list[str]
    task: str | None
    license: str | None
    language: str | None
    tags: list[str]
    params_estimated: int | None
    checklist_band: str
    checklist_missing: list[str]
    markdown: str
    # How the parameter count was derived, so the card and JSON can say when
    # documented formula defaults were used. Optional so existing positional
    # construction keeps working.
    params_basis: Basis | None = None

    def as_dict(self) -> dict:
        """JSON-ready payload, stable across both config-source adapters."""
        return {
            "name": self.name,
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "task": self.task,
            "license": self.license,
            "language": self.language,
            "tags": list(self.tags),
            "params_estimated": self.params_estimated,
            "params_basis": self.params_basis.value if self.params_basis is not None else None,
            "checklist_band": self.checklist_band,
            "checklist_missing": list(self.checklist_missing),
        }


def generate_card(
    config: dict,
    *,
    name: str | None = None,
    license_: str | None = None,
    language: str | None = None,
    tags: list[str] | None = None,
) -> CardResult:
    """Config source plus metadata in; one finished card result out."""
    facts = facts_from(config, name, license_, language, tags)
    found = estimate(facts.config)
    params = found.count if found is not None else None
    basis = found.basis if found is not None else None
    checklist = score_checklist(facts, params)
    task = facts.task_info()
    return CardResult(
        name=facts.name,
        model_type=facts.model_type,
        architectures=facts.architectures,
        task=task[0] if task else None,
        license=facts.license,
        language=facts.language,
        tags=list(facts.tags),
        params_estimated=params,
        checklist_band=checklist.band,
        checklist_missing=list(checklist.missing),
        markdown=render_card(facts, params, checklist, basis=basis),
        params_basis=basis,
    )
