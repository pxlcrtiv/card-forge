"""card-forge core: task inference, params estimation, card rendering.

Everything here is pure stdlib and deterministic: same config bytes in,
same card bytes out. Config diffing lives in :mod:`card_forge.diff`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

# Config diffing lives in card_forge.diff; these names stay importable from
# core for existing callers.
from .diff import ConfigDiff, diff_configs, normalize_config
from .identity import model_name, source_name_of
from .license import LicenseVerdict, detect_license, resolve_license

__all__ = [
    "ARCH_TASKS",
    "Basis",
    "Checklist",
    "ConfigDiff",
    "Estimate",
    "LicenseVerdict",
    "ModelFacts",
    "detect_license",
    "diff_configs",
    "estimate",
    "estimate_params",
    "facts_from",
    "normalize_config",
    "render_card",
    "render_diff",
    "resolve_license",
    "score_checklist",
]

# arch -> (task, recommended metrics, usage snippet, limitation text)
ARCH_TASKS: dict[str, tuple[str, str, str, str]] = {
    "BertForSequenceClassification": (
        "text-classification",
        "accuracy (per-class F1 for imbalanced sets)",
        'classifier = pipeline("text-classification", model="<model-id>")',
        "Scores depend heavily on the training distribution; verify on your own label set before rollout.",
    ),
    "BertForTokenClassification": (
        "token-classification",
        "span-level precision / recall / F1",
        'ner = pipeline("token-classification", model="<model-id>")',
        "Entity boundary errors are common; evaluate on your annotation scheme, not a borrowed one.",
    ),
    "BertForQuestionAnswering": (
        "question-answering",
        "exact match + (SQuAD-style) F1",
        'qa = pipeline("question-answering", model="<model-id>")',
        "Extractive readers cannot answer questions whose evidence is not literally present in the context.",
    ),
    "GPT2LMHeadModel": (
        "text-generation",
        "perplexity; human preference for open-ended use",
        'gen = pipeline("text-generation", model="<model-id>")',
        "Generated text can be plausible but wrong; add a verification layer for any factual use.",
    ),
    "T5ForConditionalGeneration": (
        "text2text-generation",
        "task-appropriate (ROUGE for summarization, sacreBLEU for MT)",
        't5 = pipeline("text2text-generation", model="<model-id>")',
        "T5-style models are strong at format transfer; measure the target task, not just fluency.",
    ),
    "WhisperForConditionalGeneration": (
        "automatic-speech-recognition",
        "WER on the target accent/domain, not just LibriSpeech",
        'asr = pipeline("automatic-speech-recognition", model="<model-id>")',
        "WER collapses on out-of-domain audio: music, accents, and jargon need their own eval set.",
    ),
    "WhisperForAudioClassification": (
        "audio-classification",
        "accuracy + per-class F1",
        'clf = pipeline("audio-classification", model="<model-id>")',
        "Audio classifiers inherit dataset biases (speaker, channel); audit per-subgroup.",
    ),
    "CLIPModel": (
        "zero-shot-image-classification",
        "top-k accuracy over candidate label sets",
        'zs = pipeline("zero-shot-image-classification", model="<model-id>")',
        "Zero-shot accuracy is label-set-dependent: change the candidate labels and the ranking changes.",
    ),
    "ViTForImageClassification": (
        "image-classification",
        "top-1 / top-5 accuracy (calibrated per domain)",
        'vit = pipeline("image-classification", model="<model-id>")',
        "Vision models perform far below benchmark figures on out-of-distribution inputs; test the real distribution.",
    ),
    "Qwen2ForCausalLM": (
        "text-generation",
        "perplexity; task benchmarks; alignment evals for chat variants",
        'gen = pipeline("text-generation", model="<model-id>")',
        "Chat variants are alignment-tuned: benchmark refusal behavior and harmful-content handling as features.",
    ),
}


@dataclass
class ModelFacts:
    name: str
    config: dict
    license: str | None = None
    language: str | None = None
    tags: list[str] = field(default_factory=list)
    source: str = "local"

    @property
    def model_type(self) -> str | None:
        return self.config.get("model_type")

    @property
    def architectures(self) -> list[str]:
        archs = self.config.get("architectures") or []
        if isinstance(archs, str):
            return [archs]
        return [str(a) for a in archs] if archs else []

    def task_info(self) -> tuple[str, ...] | None:
        for arch in self.architectures:
            if arch in ARCH_TASKS:
                return ARCH_TASKS[arch]
        return None


def facts_from(
    config: dict,
    name: str | None,
    license_: str | None,
    language: str | None,
    tags: list[str] | None,
) -> ModelFacts:
    """Build facts from a config dict and author metadata (one owner)."""
    return ModelFacts(
        name=model_name(config, author_name=name, source_name=source_name_of(config)),
        config=config,
        license=license_,
        language=language,
        tags=tags or [],
    )


@dataclass
class Checklist:
    band: str
    missing: list[str] = field(default_factory=list)


class Basis(str, Enum):
    """How a parameter count was derived."""

    FORMULA = "formula"
    FORMULA_DEFAULTS = "formula with documented defaults"


@dataclass(frozen=True)
class Estimate:
    """A parameter count and the basis for it."""

    count: int
    basis: Basis


def _h(config: dict, *keys: str) -> int | None:
    """First present int field among keys (walks nested dicts for clip-style)."""
    for key in keys:
        raw = config.get(key)
        if isinstance(raw, (int, float)):
            return int(raw)
    for value in config.values():
        if isinstance(value, dict):
            hit = _h(value, *keys)
            if hit is not None:
                return hit
    return None


# Named fallbacks owned by the Whisper rule, not shared arithmetic.
_WHISPER_DEFAULT_VOCAB = 51865
_WHISPER_DEFAULT_MEL_BINS = 80
# Token/type/position embeddings cost 4 * vocab * hidden in the generic formula.
_TOKEN_EMBEDDING_MULTIPLIER = 4


def _stack_geometry(config: dict[str, Any]) -> tuple[int, int] | None:
    """Hidden size and layer count, or None when the config lacks either."""
    hidden = _h(config, "hidden_size", "d_model", "n_embd")
    layers = _h(config, "num_hidden_layers", "n_layer", "decoder_layers", "encoder_layers")
    if hidden is None or layers is None:
        return None
    return hidden, layers


def _estimate_generic(config: dict[str, Any]) -> tuple[int, Basis] | None:
    """One encoder/decoder stack plus token/type/position embeddings."""
    hidden = _h(config, "hidden_size", "d_model", "n_embd")
    layers = _h(config, "num_hidden_layers", "n_layer", "decoder_layers", "encoder_layers")
    vocab = _h(config, "vocab_size", "n_vocab")
    if hidden is None or layers is None:
        return None
    base = 12 * hidden * hidden * layers + (vocab or 0) * hidden * _TOKEN_EMBEDDING_MULTIPLIER
    return base, Basis.FORMULA


def _estimate_whisper(config: dict[str, Any]) -> tuple[int, Basis] | None:
    """Separate encoder and decoder stacks, plus token and mel projections."""
    geom = _stack_geometry(config)
    if geom is None:
        return None
    hidden, layers = geom
    vocab = _h(config, "vocab_size", "n_vocab")
    encoder_layers = _h(config, "encoder_layers", "num_hidden_layers") or layers
    decoder_layers = _h(config, "decoder_layers") or encoder_layers
    mel_bins = _h(config, "num_mel_bins")
    defaulted = False
    if mel_bins is None:
        mel_bins = _WHISPER_DEFAULT_MEL_BINS
        defaulted = True
    if not vocab:
        vocab = _WHISPER_DEFAULT_VOCAB
        defaulted = True
    base = (
        12 * hidden * hidden * (encoder_layers + decoder_layers)
        + vocab * hidden
        + mel_bins * hidden
    )
    return base, Basis.FORMULA_DEFAULTS if defaulted else Basis.FORMULA


def _estimate_clip(config: dict[str, Any]) -> tuple[int, Basis] | None:
    """Two independent vision and text encoders."""
    geom = _stack_geometry(config)
    if geom is None:
        return None
    hidden, layers = geom
    vision = config.get("vision_config", {})
    text = config.get("text_config", {})
    vision_hidden = _h(vision, "hidden_size") or hidden
    vision_layers = _h(vision, "num_hidden_layers") or layers
    text_hidden = _h(text, "hidden_size") or hidden
    text_layers = _h(text, "num_hidden_layers") or layers
    vocab = _h(config, "vocab_size", "n_vocab")
    base = (
        12 * vision_hidden * vision_hidden * vision_layers
        + 12 * text_hidden * text_hidden * text_layers
    )
    if vocab:
        base += vocab * text_hidden
    return base, Basis.FORMULA


def _is_whisper(config: dict[str, Any]) -> bool:
    return "whisper" in (config.get("model_type") or "")


def _is_clip(config: dict[str, Any]) -> bool:
    return "clip" in (config.get("model_type") or "")


def _matches_any(config: dict[str, Any]) -> bool:
    return True


@dataclass(frozen=True)
class _Rule:
    matches: Callable[[dict[str, Any]], bool]
    estimate: Callable[[dict[str, Any]], tuple[int, Basis] | None]


# One rule per family, tried in order. The residual rule is the old shared
# else branch: BERT, GPT-2, Qwen and any other single-stack architecture.
_RULES: tuple[_Rule, ...] = (
    _Rule(_is_whisper, _estimate_whisper),
    _Rule(_is_clip, _estimate_clip),
    _Rule(_matches_any, _estimate_generic),
)


def estimate(config: dict[str, Any]) -> Estimate | None:
    """Estimate parameter count from config geometry.

    Returns the first family rule that applies as an ``Estimate`` carrying
    the count and the basis for it, or ``None`` when the config does not
    describe enough geometry to estimate.
    """
    for rule in _RULES:
        if rule.matches(config):
            result = rule.estimate(config)
            if result is not None:
                count, basis = result
                return Estimate(count, basis)
    return None


def estimate_params(facts: ModelFacts) -> int | None:
    """Return only the count from an estimate.

    Deprecated: the basis is part of the estimate contract, so callers that
    care how a count was derived should use :func:`estimate`. Kept as a thin
    compatibility wrapper so existing importers keep working; the generation
    facade no longer uses it and no longer drops the basis.
    """
    found = estimate(facts.config)
    return found.count if found is not None else None


def _resolve_for_license(
    license_verdict: LicenseVerdict | None,
    facts: ModelFacts,
) -> LicenseVerdict:
    """Use the verdict when given, else treat ``facts.license`` as a bare declaration."""
    if license_verdict is not None:
        return license_verdict
    declared = facts.license or None
    return LicenseVerdict(declared, None, declared or "unspecified")


def score_checklist(
    facts: ModelFacts,
    params: int | None,
    license_verdict: LicenseVerdict | None = None,
) -> Checklist:
    """0-100 documentation-completeness score with an actionable miss list.

    The license item scores the author's declaration, not a sniffed LICENSE
    file: detection fills the card, but only a declaration satisfies the
    checklist.
    """
    verdict = _resolve_for_license(license_verdict, facts)
    declared = verdict.declared
    score = 0
    missing: list[str] = []
    sections = [
        (facts.name and facts.name != "unnamed-model", 15, "model name"),
        (
            declared is not None and declared not in ("unspecified", "custom (unrecognized)"),
            15,
            "declared license",
        ),
        (bool(facts.task_info()), 15, "task inference"),
        (params is not None, 15, "parameter estimate"),
        (bool(facts.architectures), 10, "architecture"),
        (bool(facts.language), 10, "language field"),
        (len(facts.tags) >= 2, 10, "at least 2 tags"),
        (bool(str(facts.config.get("model_type", ""))), 10, "model_type"),
    ]
    for ok, weight, label in sections:
        if ok:
            score += weight
        else:
            missing.append(label)
    if score >= 80:
        band = "A"
    elif score >= 60:
        band = "B"
    elif score >= 40:
        band = "C"
    else:
        band = "D"
    return Checklist(band=band, missing=missing)


def _params_line(params: int | None, basis: Basis | None) -> str:
    """Format a parameter count, qualifying it with its basis when known."""
    if not params:
        # Keeps the previous rendering for a falsy count (0 or None).
        return "not estimable from config"
    if basis is Basis.FORMULA_DEFAULTS:
        return f"{params:,} (estimated with documented defaults)"
    return f"{params:,} (estimated)"


def render_card(
    facts: ModelFacts,
    params: int | None,
    checklist: Checklist,
    *,
    basis: Basis | None = None,
    license_verdict: LicenseVerdict | None = None,
) -> str:
    """Deterministic markdown model card (no timestamps).

    ``basis`` qualifies the parameter count: when the formula used documented
    defaults, the line says so instead of a bare ``(estimated)``. The license
    line shows the verdict's display, so a sniffed license appears with its
    provenance and a declaration wins without it.
    """
    verdict = _resolve_for_license(license_verdict, facts)
    task = facts.task_info()
    lines = [
        f"# {facts.name or 'unnamed-model'}",
        "",
        f"- **License:** {verdict.display}",
        f"- **Model type:** {facts.model_type or 'unknown'}",
        f"- **Architectures:** {', '.join(facts.architectures) or 'unknown'}",
        f"- **Language:** {facts.language or 'unspecified'}",
        f"- **Parameters:** {_params_line(params, basis)}",
        f"- **Checklist score:** {checklist.band}",
        "",
        "## Intended use",
        "",
    ]
    if task:
        lines += [
            f"- Task: `{task[0]}`",
            f"- Metrics: {task[1]}",
            "",
            "```python",
            task[2].replace("<model-id>", facts.name or "<model-id>"),
            "```",
            "",
        ]
    else:
        lines += [
            "- Task could not be inferred from the architecture; add a `pipeline_tag`/description.",
            "",
        ]
    lines += ["## Limitations and risks", ""]
    if task:
        lines += [f"- {task[3]}", ""]
    lines += [
        "- This card was generated from config facts; benchmark numbers,",
        "  training data details, and bias evaluations must be filled in by",
        "  the model author.",
        "",
        "## Metrics",
        "",
        f"- Recommended: {task[1] if task else 'task-specific (see Intended use)'}",
        "- _None reported yet._",
        "",
        "## Checklist (for the author)",
        "",
    ]
    if checklist.missing:
        lines += [f"- [ ] {m}" for m in checklist.missing]
    else:
        lines += ["- [x] All checklist items covered by generated content."]
    lines += ["", "_Generated by `card-forge`; deterministic given config and metadata._"]
    return "\n".join(lines)


# ------------------------------------------------------------------ diffing shim
def render_diff(d: ConfigDiff) -> str:
    """Deprecated compatibility wrapper: use ``d.render_markdown()``."""
    return d.render_markdown()
