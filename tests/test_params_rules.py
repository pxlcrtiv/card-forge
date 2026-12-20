"""Parameter estimation through the registered per-family rule interface.

The public contract: ``estimate(config)`` returns one ``Estimate`` carrying the
count and how it was derived (``Basis.FORMULA`` or
``Basis.FORMULA_DEFAULTS``), or ``None`` when the config does not describe
enough geometry to estimate. ``estimate_params`` keeps the old facts-based
signature and returns the count alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from card_forge.core import (
    Basis,
    Estimate,
    estimate,
    estimate_params,
    facts_from,
)

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "card_forge" / "data" / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))


BERT = load_fixture("bert-tiny-config.json")
GPT2 = load_fixture("gpt2-tiny-config.json")
WHISPER = load_fixture("whisper-tiny-config.json")
CLIP = load_fixture("clip-tiny-config.json")


def test_estimate_bert_tiny_returns_formula_basis():
    assert estimate(BERT) == Estimate(4 * 30522 * 128 + 12 * 128 * 128 * 2, Basis.FORMULA)


def test_estimate_gpt2_tiny_returns_formula_basis():
    assert estimate(GPT2) == Estimate(4 * 50257 * 128 + 12 * 128 * 128 * 2, Basis.FORMULA)


def test_estimate_whisper_tiny_returns_formula_basis():
    assert estimate(WHISPER) == Estimate(12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384, Basis.FORMULA)


def test_estimate_clip_tiny_returns_formula_basis():
    vh = th = 64
    vl = tl = 2
    expected = 12 * vh * vh * vl + 12 * th * th * tl + 30522 * th
    assert estimate(CLIP) == Estimate(expected, Basis.FORMULA)


def test_estimate_whisper_without_num_mel_bins_is_defaulted():
    # A Whisper config need not spell out num_mel_bins; the 80-bin default
    # must be a real fallback reported as such, not silently passed off as
    # a plain formula.
    cfg = {k: v for k, v in WHISPER.items() if k != "num_mel_bins"}
    found = estimate(cfg)
    assert found is not None
    assert found.count == 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384
    assert found.basis is Basis.FORMULA_DEFAULTS


def test_estimate_whisper_without_vocab_size_is_defaulted():
    cfg = {k: v for k, v in WHISPER.items() if k != "vocab_size"}
    found = estimate(cfg)
    assert found is not None
    assert found.count == 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384
    assert found.basis is Basis.FORMULA_DEFAULTS


def test_estimate_whisper_zero_mel_bins_is_not_defaulted():
    # 0 is a present value, so it is used as-is; only a missing key falls
    # back to the documented 80-bin default. Pins the difference between
    # "missing" and "zero" in the mel-bin lookup.
    cfg = dict(WHISPER)
    cfg["num_mel_bins"] = 0
    assert estimate(cfg) == Estimate(12 * 384 * 384 * 8 + 51865 * 384, Basis.FORMULA)


def test_estimate_whisper_zero_vocab_uses_documented_default():
    # The vocab fallback is truthiness-based, so an explicit 0 still takes
    # the default. Both this and the mel-bin test above pin the asymmetry.
    cfg = dict(WHISPER)
    cfg["vocab_size"] = 0
    assert estimate(cfg) == Estimate(12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384, Basis.FORMULA_DEFAULTS)


def test_estimate_whisper_decoder_falls_back_to_encoder_layers():
    # With decoder_layers absent the decoder reuses the encoder's layer
    # count, not the top-level num_hidden_layers. Pins the fallback target.
    cfg = dict(WHISPER)
    cfg["num_hidden_layers"] = 8
    cfg["encoder_layers"] = 4
    cfg.pop("decoder_layers")
    assert estimate(cfg) == Estimate(12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384, Basis.FORMULA)


def test_estimate_clip_vocab_term_uses_text_hidden():
    # The embedding term is multiplied by the *text* hidden size, not the
    # vision one; the two differ in this config so a swap changes the count.
    cfg = json.loads(json.dumps(CLIP))
    cfg["vision_config"]["hidden_size"] = 32
    cfg["text_config"]["hidden_size"] = 64
    expected = 12 * 32 * 32 * 2 + 12 * 64 * 64 * 2 + 30522 * 64
    assert estimate(cfg) == Estimate(expected, Basis.FORMULA)


def test_estimate_clip_reads_subconfigs_not_top_level_geometry():
    # The CLIP rule must read vision_config/text_config explicitly; a generic
    # nested walk would pick up top-level keys if a config happens to carry
    # them, changing the split-encoder count.
    cfg = dict(CLIP)
    cfg["hidden_size"] = 999
    cfg["num_hidden_layers"] = 99
    expected = 12 * 64 * 64 * 2 + 12 * 64 * 64 * 2 + 30522 * 64
    assert estimate(cfg) == Estimate(expected, Basis.FORMULA)


def test_estimate_unknown_family_uses_generic_formula():
    # Previously this fell through the whisper/clip substring dispatch into
    # the shared else branch; it is now an explicit residual family rule.
    cfg = {"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "vocab_size": 1000}
    assert estimate(cfg) == Estimate(4 * 1000 * 64 + 12 * 64 * 64 * 2, Basis.FORMULA)


def test_estimate_without_geometry_returns_none():
    cfg = {"model_type": "bert", "architectures": ["BertForSequenceClassification"]}
    assert estimate(cfg) is None


def test_estimate_is_pure_does_not_alias_the_input():
    # The result is computed once and returned by value; mutating the config
    # afterwards must not change it.
    cfg = dict(WHISPER)
    found = estimate(cfg)
    cfg["hidden_size"] = 1
    cfg["num_mel_bins"] = 0
    assert found == Estimate(12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384, Basis.FORMULA)


@pytest.mark.parametrize(
    "config",
    [BERT, GPT2, WHISPER, CLIP],
    ids=["bert", "gpt2", "whisper", "clip"],
)
def test_estimate_params_still_returns_count(config):
    found = estimate(config)
    assert found is not None
    assert estimate_params(facts_from(config, None, None, None, None)) == found.count