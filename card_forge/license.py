"""License truth: author declaration first, LICENSE-file sniff second.

A declaration is what the model author states. A sniffed LICENSE file is
evidence about the same thing: it fills the card with provenance, but it is
never promoted to a declaration, because the checklist scores what the
author declared, not what a file happens to contain.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

#: License keys recognized in a LICENSE file, in sniff order.
KNOWN_LICENSES: tuple[str, ...] = (
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "cc-by-4.0",
    "cc-by-sa-4.0",
    "cc-by-nc-4.0",
    "lgpl-3.0",
    "gpl-3.0",
    "mozilla-2.0",
)

#: File names sniffed, in priority order.
_LICENSE_NAMES: tuple[str, ...] = ("LICENSE", "LICENSE.md", "LICENSE.txt")

#: Values that count as no usable declaration.
_NON_DECLARATIONS = frozenset({"unspecified", "custom (unrecognized)"})


@dataclass(frozen=True)
class LicenseVerdict:
    """Resolved license truth: what was declared, what was detected, what to show."""

    declared: str | None
    detected: str | None
    display: str


def _sniff(root: Path) -> tuple[str, str] | None:
    """Return ``(license key, file name)`` for the first LICENSE file in root."""
    for name in _LICENSE_NAMES:
        path = root / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:4000].lower()
        for known in KNOWN_LICENSES:
            if known in text:
                return known, name
        return "custom (unrecognized)", name
    return None


def resolve_license(
    declared: str | None,
    source_root: str | Path | None,
) -> LicenseVerdict:
    """Resolve the license to show.

    Precedence: author declaration, else LICENSE-file sniff, else
    ``"unspecified"``. The detected value is recorded separately so callers
    can keep a declaration distinct from the evidence that filled the gap.
    """
    value = declared.strip() if isinstance(declared, str) and declared.strip() else None
    root = Path(source_root) if source_root else None
    sniffed = _sniff(root) if root is not None else None
    if value is not None:
        return LicenseVerdict(value, sniffed[0] if sniffed is not None else None, value)
    if sniffed is not None:
        key, name = sniffed
        return LicenseVerdict(None, key, f"{key} (detected from {name})")
    return LicenseVerdict(None, None, "unspecified")


def detect_license(root: Path | None, declared: str | None) -> str:
    """Legacy: resolved license key without provenance.

    New code should use :func:`resolve_license`, which also reports the
    detected value and a display string carrying the source file.
    """
    verdict = resolve_license(declared, root)
    return verdict.declared or verdict.detected or "unspecified"
