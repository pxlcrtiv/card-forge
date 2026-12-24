"""One module owns the path from config facts to a finished model card.

Callers hand over a config dict plus author metadata; fact building, the
parameter estimate, checklist scoring, markdown rendering and the JSON
payload all stay behind this interface. Config loading (a local file or a
live Hub fetch) remains the caller's adapter at this seam.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .core import Basis, estimate, facts_from, render_card, score_checklist
from .license import resolve_license


@dataclass(frozen=True)
class CardResult:
    """A finished card: its facts, score, markdown and JSON representation."""

    name: str
    model_type: str | None
    architectures: list[str]
    task: str | None
    # The license shown on the card: author declaration, else detected license
    # with provenance, else "unspecified".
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
    source_root: str | Path | None = None,
) -> CardResult:
    """Config source plus metadata in; one finished card result out.

    ``source_root`` is the directory the license sniff reads (a model
    directory, or the parent of a config file). When it is omitted there is
    nothing to sniff, so an undeclared license stays unspecified.
    """
    facts = facts_from(config, name, license_, language, tags)
    verdict = resolve_license(license_, source_root)
    found = estimate(facts.config)
    params = found.count if found is not None else None
    basis = found.basis if found is not None else None
    checklist = score_checklist(facts, params, verdict)
    task = facts.task_info()
    return CardResult(
        name=facts.name,
        model_type=facts.model_type,
        architectures=facts.architectures,
        task=task[0] if task else None,
        license=verdict.display,
        language=facts.language,
        tags=list(facts.tags),
        params_estimated=params,
        checklist_band=checklist.band,
        checklist_missing=list(checklist.missing),
        markdown=render_card(facts, params, checklist, basis=basis, license_verdict=verdict),
        params_basis=basis,
    )
