"""The one owner of model identity: "what model is this?"."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

#: Config key that may carry an explicit model name (legacy/programmatic input).
MODEL_NAME_KEY = "_model_name"

#: Keys that identify the model rather than describe it. They are excluded
#: from config diffs by name, so diffing does not depend on an underscore
#: convention or on a loader writing identity into the config.
IDENTITY_KEYS: frozenset[str] = frozenset({MODEL_NAME_KEY})

#: Last-resort name when no config, explicit name, or source name is known.
UNNAMED_MODEL = "unnamed-model"


class LoadedConfig(dict):
    """A config mapping that also remembers the name its source suggests.

    The name is provenance, not configuration: it is not a key in the mapping,
    so it never appears in diffs or card fields unless a caller asks for it.
    """

    __slots__ = ("source_name",)

    def __init__(self, data: Mapping[str, Any], source_name: str | None = None) -> None:
        super().__init__(data)
        self.source_name = source_name


def source_name_of(config: Mapping[str, Any]) -> str | None:
    """Return the name a config source suggests, if the mapping carries one."""
    return getattr(config, "source_name", None)


def model_name(
    config: Mapping[str, Any],
    *,
    author_name: str | None = None,
    source_name: str | None = None,
    default: str = UNNAMED_MODEL,
) -> str:
    """Return the model's name using the single documented precedence.

    1. ``author_name`` — an explicit caller/author name (CLI ``--name``).
    2. ``_model_name`` in the config — an explicit field in the input.
    3. ``source_name`` — the name the config source suggests (model
       directory, Hub repo id, config file stem).
    4. ``default`` — a placeholder when none of the above exists.

    Loaders must not write the name into the config mapping; they pass it as
    ``source_name`` so config contents stay exactly what was loaded.
    """
    if author_name:
        return str(author_name)
    configured = config.get(MODEL_NAME_KEY)
    if configured:
        return str(configured)
    if source_name:
        return str(source_name)
    return default