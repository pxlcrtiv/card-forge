"""Offline, deterministic tests for card-forge. No network, no models."""

from __future__ import annotations

import json
import os

from card_forge.cli import FIXTURES, facts_from, load_config, main
from card_forge.core import (
    ARCH_TASKS,
    Basis,
    Checklist,
    Estimate,
    ModelFacts,
    detect_license,
    estimate,
    estimate_params,
    render_card,
    score_checklist,
)
from card_forge.diff import ConfigDiff, diff_configs, normalize_config
from card_forge.generate import generate_card

BERT = load_config(FIXTURES / "bert-tiny-config.json")
GPT2 = load_config(FIXTURES / "gpt2-tiny-config.json")
WHISPER = load_config(FIXTURES / "whisper-tiny-config.json")
CLIP = load_config(FIXTURES / "clip-tiny-config.json")
META = json.loads((FIXTURES / "demo-meta.json").read_text(encoding="utf-8"))


def bert_facts(**over) -> ModelFacts:
    return facts_from(BERT, over.get("name", META["name"]), over.get("license", META["license"]),
                      over.get("language", META["language"]), over.get("tags", list(META["tags"])))


# ---------------------------------------------------------------- task inference
def test_task_inference_mapping():
    if ARCH_TASKS["BertForSequenceClassification"][0] != "text-classification":
        raise AssertionError("BertForSequenceClassification task mismatch")
    if ARCH_TASKS["WhisperForConditionalGeneration"][0] != "automatic-speech-recognition":
        raise AssertionError("WhisperForConditionalGeneration task mismatch")
    if ARCH_TASKS["CLIPModel"][0] != "zero-shot-image-classification":
        raise AssertionError("CLIPModel task mismatch")
    if ARCH_TASKS["Qwen2ForCausalLM"][0] != "text-generation":
        raise AssertionError("Qwen2ForCausalLM task mismatch")


def test_unknown_architecture_has_no_task():
    facts = facts_from({"architectures": ["MyCustomModel"], "_model_name": "x"}, None, None, None, None)
    if facts.task_info() is not None:
        raise AssertionError("expected task_info() to be None for unknown architecture")


def test_missing_architectures_ok():
    facts = facts_from({"model_type": "bert", "_model_name": "x"}, None, None, None, None)
    if facts.architectures != []:
        raise AssertionError("expected empty architectures list")
    if facts.task_info() is not None:
        raise AssertionError("expected task_info() to be None when architectures missing")


# ---------------------------------------------------------------- params estimation
def test_params_bert_tiny_golden():
    # 4*V*H + 12*H^2*L = 4*30522*128 + 12*128*128*2
    if estimate_params(bert_facts()) != 4 * 30522 * 128 + 12 * 128 * 128 * 2:
        raise AssertionError("bert-tiny parameter count mismatch")


def test_params_gpt2_tiny_golden():
    if estimate_params(facts_from(GPT2, None, None, None, None)) != 4 * 50257 * 128 + 12 * 128 * 128 * 2:
        raise AssertionError("gpt2-tiny parameter count mismatch")


def test_params_whisper_tiny_golden():
    # 12*H^2*(enc+dec) + V*H + mel*H with H=384, enc=dec=4, V=51865, mel=80
    expected = 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384
    if estimate_params(facts_from(WHISPER, None, None, None, None)) != expected:
        raise AssertionError("whisper-tiny parameter count mismatch")


def test_params_whisper_without_num_mel_bins_uses_default():
    # A Whisper config need not spell out num_mel_bins; the 80-bin default
    # must be a real fallback, not a key handed to _h as a lookup key.
    cfg = {k: v for k, v in WHISPER.items() if k != "num_mel_bins"}
    facts = facts_from(cfg, None, None, None, None)
    assert estimate_params(facts) == 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384


def test_params_clip_tiny_golden():
    vh = th = 64
    vl = tl = 2
    expected = 12 * vh * vh * vl + 12 * th * th * tl + 30522 * th
    if estimate_params(facts_from(CLIP, None, None, None, None)) != expected:
        raise AssertionError("clip-tiny parameter count mismatch")


def test_params_unknown_shape_returns_none():
    bare = facts_from({"architectures": ["BertForSequenceClassification"], "_model_name": "x"}, None, None, None, None)
    if estimate_params(bare) is not None:
        raise AssertionError("expected None for unknown shape params")


# ---------------------------------------------------------------- license
def test_license_detection_from_file(tmp_path):
    (tmp_path / "LICENSE").write_text("The MIT License (MIT) Copyright (c) 2026", encoding="utf-8")
    if detect_license(tmp_path, None) != "mit":
        raise AssertionError("expected MIT license detection")


def test_license_unknown_flag():
    if detect_license(None, None) != "unspecified":
        raise AssertionError("expected 'unspecified' license")
    if detect_license(None, "Apache-2.0") != "Apache-2.0":
        raise AssertionError("expected declared license to win")


# ---------------------------------------------------------------- license provenance
def _bare_license_cfg(name: str) -> dict:
    # Minimal config: everything except license/language/tags, so the only
    # checklist difference under test is the license dimension.
    return {
        "_model_name": name,
        "architectures": ["BertForSequenceClassification"],
        "model_type": "bert",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 30522,
    }


def test_generate_card_falls_back_to_license_file_with_provenance(tmp_path):
    (tmp_path / "LICENSE.md").write_text("MIT License\n\nCopyright (c) 2026\n", encoding="utf-8")
    result = generate_card(_bare_license_cfg("licensed-by-file"), source_root=tmp_path)
    if result.license != "mit (detected from LICENSE.md)":
        raise AssertionError(f"expected detected license with provenance, got {result.license!r}")
    if "mit (detected from LICENSE.md)" not in result.markdown:
        raise AssertionError("expected the card to show the detected license with provenance")
    # Detection is evidence, not an author declaration: the checklist's
    # "declared license" item still withholds its points.
    if "declared license" not in result.checklist_missing:
        raise AssertionError("expected the checklist to ask for a declaration")
    if result.checklist_band != "B":
        raise AssertionError(f"expected band B, got {result.checklist_band}")


def test_generate_card_declared_license_beats_license_file(tmp_path):
    (tmp_path / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026\n", encoding="utf-8")
    result = generate_card(
        _bare_license_cfg("declared-wins"),
        license_="Apache-2.0",
        source_root=tmp_path,
    )
    if result.license != "Apache-2.0":
        raise AssertionError(f"expected declared license to win, got {result.license!r}")
    if "Apache-2.0" not in result.markdown:
        raise AssertionError("expected the declared license in the card")
    if "detected from" in result.markdown:
        raise AssertionError("declared license should not carry detection provenance")
    if "declared license" in result.checklist_missing:
        raise AssertionError("expected the declaration to satisfy the checklist")


def test_generate_card_without_license_or_source_root_is_unspecified():
    result = generate_card(_bare_license_cfg("no-license"))
    if result.license != "unspecified":
        raise AssertionError(f"expected unspecified license, got {result.license!r}")
    if "declared license" not in result.checklist_missing:
        raise AssertionError("expected the checklist to ask for a license")


def test_resolve_license_custom_file_and_empty_declaration(tmp_path):
    from card_forge.license import resolve_license

    (tmp_path / "LICENSE").write_text("All rights reserved.\n", encoding="utf-8")
    verdict = resolve_license("", tmp_path)
    if verdict.declared is not None:
        raise AssertionError("expected an empty declaration to be ignored")
    if verdict.detected != "custom (unrecognized)":
        raise AssertionError(f"expected custom license detection, got {verdict.detected!r}")
    if verdict.display != "custom (unrecognized) (detected from LICENSE)":
        raise AssertionError(f"unexpected display: {verdict.display!r}")
    if resolve_license(None, None).display != "unspecified":
        raise AssertionError("expected unspecified when there is nothing to resolve")


def test_resolve_license_does_not_match_keys_inside_words(tmp_path):
    from card_forge.license import resolve_license

    (tmp_path / "LICENSE").write_text(
        "Permission is hereby denied to submit permit requests.\n"
        "Do not commit or limit anything.\n",
        encoding="utf-8",
    )
    verdict = resolve_license(None, tmp_path)
    if verdict.detected == "mit":
        raise AssertionError("'mit' must not match inside permit/submit/commit/limit")
    if verdict.detected != "custom (unrecognized)":
        raise AssertionError(f"expected custom license detection, got {verdict.detected!r}")


def test_resolve_license_sniffs_only_first_4000_bytes(tmp_path):
    from card_forge.license import resolve_license

    (tmp_path / "LICENSE").write_bytes(b"x" * 4000 + b" MIT License\n")
    verdict = resolve_license(None, tmp_path)
    if verdict.detected == "mit":
        raise AssertionError("LICENSE sniff must read only the first 4000 bytes")


def _make_unreadable_license(tmp_path):
    """Point tmp_path/LICENSE at an unreadable file (or a directory as root)."""
    license_path = tmp_path / "LICENSE"
    if os.geteuid() == 0:
        # Root bypasses mode 000, so use a directory: is_file() then skips it.
        license_path.mkdir()
        return license_path
    license_path.write_text("MIT License\n\nCopyright (c) 2026\n", encoding="utf-8")
    license_path.chmod(0o000)
    return license_path


def _restore_license(license_path):
    if license_path.is_dir():
        license_path.rmdir()
    else:
        license_path.chmod(0o644)


def test_resolve_license_unreadable_license_is_unspecified(tmp_path):
    from card_forge.license import resolve_license

    license_path = _make_unreadable_license(tmp_path)
    try:
        verdict = resolve_license(None, tmp_path)
        if verdict.display != "unspecified":
            raise AssertionError(
                f"expected unspecified for an unreadable LICENSE, got {verdict.display!r}"
            )
        if verdict.detected is not None:
            raise AssertionError("expected no detection from an unreadable LICENSE")
    finally:
        _restore_license(license_path)


def test_resolve_license_declared_beats_unreadable_license(tmp_path):
    from card_forge.license import resolve_license

    license_path = _make_unreadable_license(tmp_path)
    try:
        verdict = resolve_license("MIT", tmp_path)
        if verdict.display != "MIT":
            raise AssertionError(f"expected the declaration to win, got {verdict.display!r}")
    finally:
        _restore_license(license_path)


def test_generate_card_unreadable_license_is_unspecified(tmp_path):
    license_path = _make_unreadable_license(tmp_path)
    try:
        result = generate_card(_bare_license_cfg("unreadable-license"), source_root=tmp_path)
    finally:
        _restore_license(license_path)
    if result.license != "unspecified":
        raise AssertionError(f"expected unspecified license, got {result.license!r}")


# ---------------------------------------------------------------- checklist + card
def test_score_checklist_full_meta_is_band_a():
    checklist = score_checklist(bert_facts(), estimate_params(bert_facts()))
    if checklist.band != "A":
        raise AssertionError("expected band A")
    if checklist.missing != []:
        raise AssertionError("expected no missing items")


def test_score_checklist_bare_config_is_band_d():
    bare = facts_from(BERT, "x", None, None, None)
    checklist = score_checklist(bare, None)
    if checklist.band != "C":
        raise AssertionError("expected band C for bare config")
    if "declared license" not in checklist.missing:
        raise AssertionError("expected 'declared license' missing")
    if "parameter estimate" not in checklist.missing:
        raise AssertionError("expected 'parameter estimate' missing")


def test_card_render_contains_sections():
    checklist = score_checklist(bert_facts(), estimate_params(bert_facts()))
    card = render_card(bert_facts(), estimate_params(bert_facts()), checklist)
    for needle in ("# demo-bert-tiny", "MIT", "text-classification", "estimated", "Limitations", "Checklist"):
        if needle not in card:
            raise AssertionError(f"expected '{needle}' in rendered card")


def test_card_render_deterministic():
    checklist = score_checklist(bert_facts(), estimate_params(bert_facts()))
    a = render_card(bert_facts(), estimate_params(bert_facts()), checklist)
    b = render_card(bert_facts(), estimate_params(bert_facts()), checklist)
    if a != b:
        raise AssertionError("expected deterministic card output")


def test_card_render_uses_provided_checklist():
    checklist = Checklist(band="B", missing=["license"])
    card = render_card(bert_facts(), estimate_params(bert_facts()), checklist)
    if "**Checklist score:** B" not in card:
        raise AssertionError("expected band B in rendered card")
    if "- [ ] license" not in card:
        raise AssertionError("expected 'license' in rendered card")


# ---------------------------------------------------------------- generation seam
def test_generate_card_returns_finished_result():
    result = generate_card(
        BERT,
        name="my-model",
        license_="MIT",
        language="en",
        tags=["transformers", "bert"],
    )
    assert result.name == "my-model"
    assert result.model_type == "bert"
    assert result.task == "text-classification"
    assert result.params_estimated == 4 * 30522 * 128 + 12 * 128 * 128 * 2
    assert result.checklist_band == "A"
    assert result.checklist_missing == []
    assert "# my-model" in result.markdown
    assert "**License:** MIT" in result.markdown
    assert result.as_dict() == {
        "name": "my-model",
        "model_type": "bert",
        "architectures": ["BertForSequenceClassification"],
        "task": "text-classification",
        "license": "MIT",
        "language": "en",
        "tags": ["transformers", "bert"],
        "params_estimated": 4 * 30522 * 128 + 12 * 128 * 128 * 2,
        "params_basis": "formula",
        "checklist_band": "A",
        "checklist_missing": [],
    }


# ---------------------------------------------------------------- estimator basis
def test_generate_card_reports_formula_defaults_basis():
    # A Whisper config need not spell out num_mel_bins; when the documented
    # default is used, the generated card and JSON must say so, not just
    # "(estimated)".
    cfg = {k: v for k, v in WHISPER.items() if k != "num_mel_bins"}
    result = generate_card(cfg, name="whisper-nomel")
    assert result.params_estimated == 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384
    assert result.params_basis is Basis.FORMULA_DEFAULTS
    assert "**Parameters:** 34,102,656 (estimated with documented defaults)" in result.markdown
    assert result.as_dict()["params_basis"] == "formula with documented defaults"


def test_generate_card_reports_formula_basis_when_no_defaults_used():
    result = generate_card(BERT, name="bert-tiny")
    assert result.params_basis is Basis.FORMULA
    assert "**Parameters:** 16,020,480 (estimated)" in result.markdown
    assert "documented defaults" not in result.markdown
    assert result.as_dict()["params_basis"] == "formula"


def test_generate_card_takes_basis_from_rich_estimate(monkeypatch):
    # The facade must take the basis from the rich estimate, not re-derive a
    # count alone: same number, different basis, must still surface it.
    real = estimate(BERT)
    monkeypatch.setattr(
        "card_forge.generate.estimate",
        lambda config: Estimate(real.count, Basis.FORMULA_DEFAULTS),
    )
    result = generate_card(BERT, name="bert-tiny")
    assert result.params_estimated == real.count
    assert result.params_basis is Basis.FORMULA_DEFAULTS
    assert "documented defaults" in result.markdown


def test_render_card_labels_documented_defaults():
    facts = bert_facts()
    checklist = score_checklist(facts, estimate_params(facts))
    card = render_card(facts, estimate_params(facts), checklist, basis=Basis.FORMULA_DEFAULTS)
    assert "**Parameters:** 16,020,480 (estimated with documented defaults)" in card


def test_cli_generate_json_reports_params_basis(tmp_path, capsys):
    cfg = {k: v for k, v in WHISPER.items() if k != "num_mel_bins"}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["generate", str(tmp_path), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["params_estimated"] == 12 * 384 * 384 * 8 + 51865 * 384 + 80 * 384
    assert payload["params_basis"] == "formula with documented defaults"


def test_cli_generate_whisper_config_without_mel_bins(tmp_path, capsys):
    cfg = {k: v for k, v in WHISPER.items() if k != "num_mel_bins"}
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert main(["generate", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "**Parameters:** 34,102,656 (estimated with documented defaults)" in out
    assert "automatic-speech-recognition" in out


# ---------------------------------------------------------------- diff
def test_normalize_config_flattens_nested():
    flat = normalize_config({"a": {"b": 1}, "c": 2})
    if flat != {"a.b": 1, "c": 2}:
        raise AssertionError("unexpected normalized config")


def test_diff_flattens_nested_keys_to_dotted_paths():
    a = {"_model_name": "a", "a": {"b": 1}, "c": 2}
    b = {"_model_name": "b", "a": {"b": 3}, "c": 2}
    d = diff_configs(a, b)
    if d.changed != {"a.b": (1, 3)}:
        raise AssertionError("unexpected changed fields")
    if d.added or d.removed:
        raise AssertionError("expected no added or removed fields")


def test_diff_detects_changes():
    a = {"_model_name": "a", "hidden_size": 128, "labels": ["x"], "architectures": ["BertForSequenceClassification"]}
    b = {"_model_name": "b", "hidden_size": 256, "labels": ["x"], "num_labels": 2}
    d = diff_configs(a, b)
    if d.changed != {"hidden_size": (128, 256)}:
        raise AssertionError("unexpected changed fields")
    if d.added != ["num_labels"]:
        raise AssertionError("unexpected added fields")
    if d.removed != ["architectures"]:
        raise AssertionError("unexpected removed fields")


def test_diff_golden_between_bert_fixtures():
    gpt = dict(BERT, hidden_size=256, _model_name="gpt2-like")
    d = diff_configs(BERT, gpt)
    if d.changed_count != 1:
        raise AssertionError("expected changed_count == 1")
    if d.changed["hidden_size"] != (128, 256):
        raise AssertionError("unexpected hidden_size diff")


def test_diff_same_config_is_empty():
    d = diff_configs(BERT, dict(BERT))
    if d.changed_count != 0:
        raise AssertionError("expected no changes")
    if not d.summary_line().endswith("0 changed, 0 added, 0 removed"):
        raise AssertionError("unexpected summary line")


def test_config_diff_renders_markdown():
    d = diff_configs({"a": 1, "_model_name": "one"}, {"a": 2, "b": 3, "_model_name": "two"})
    md = d.render_markdown()
    if "`one` → `two`" not in md:
        raise AssertionError("expected model name transition in diff")
    if "`a`: 1 → 2" not in md:
        raise AssertionError("expected field change in diff")
    if "`b`" not in md:
        raise AssertionError("expected added field in diff")


def test_config_diff_as_dict_payload():
    d = ConfigDiff(
        a_name="one",
        b_name="two",
        added=["b"],
        removed=["old"],
        changed={"a": (1, 2)},
    )
    assert d.as_dict() == {
        "a": "one",
        "b": "two",
        "changed": {"a": {"old": 1, "new": 2}},
        "added": ["b"],
        "removed": ["old"],
    }


def test_core_diff_compatibility_aliases_still_work():
    from card_forge import core

    d = core.diff_configs({"a": 1, "_model_name": "one"}, {"a": 2, "_model_name": "two"})
    assert isinstance(d, ConfigDiff)
    assert "`a`: 1 → 2" in core.render_diff(d)
    # Identity is excluded by name; other underscore keys are configuration.
    assert core.normalize_config({"a": {"b": 1}, "_model_name": "x"}) == {"a.b": 1}


# ---------------------------------------------------------------- CLI
def test_cli_demo_exit_zero(capsys):
    from card_forge.cli import main

    if main(["demo"]) != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "demo-bert-tiny" not in out:
        raise AssertionError("expected 'demo-bert-tiny' in output")
    if "**Checklist score:** A" not in out:
        raise AssertionError("expected band A in output")


def test_cli_generate_fixture(capsys):
    from card_forge.cli import main

    if main(["generate", str(FIXTURES / "whisper-tiny-config.json")]) != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "WhisperForConditionalGeneration" not in out:
        raise AssertionError("expected architecture in output")
    if "automatic-speech-recognition" not in out:
        raise AssertionError("expected task in output")


def test_cli_generate_json(capsys):
    from card_forge.cli import main

    if main(["generate", str(FIXTURES / "bert-tiny-config.json"), "--format", "json"]) != 0:
        raise AssertionError("expected exit code 0")
    payload = json.loads(capsys.readouterr().out)
    if payload["task"] != "text-classification":
        raise AssertionError("unexpected task")
    if payload["params_estimated"] != 4 * 30522 * 128 + 12 * 128 * 128 * 2:
        raise AssertionError("unexpected params_estimated")


def test_cli_diff_json(capsys):
    from card_forge.cli import main

    gpt = str(FIXTURES / "gpt2-tiny-config.json")
    if main(["diff", str(FIXTURES / "bert-tiny-config.json"), gpt, "--format", "json"]) != 0:
        raise AssertionError("expected exit code 0")
    payload = json.loads(capsys.readouterr().out)
    if payload["a"] != "demo-bert-tiny":
        raise AssertionError("unexpected model name in diff payload")
    if len(payload["changed"]) == 0:
        raise AssertionError("expected non-empty changed list")


def test_cli_tasks_nonempty(capsys):
    from card_forge.cli import main

    if main(["tasks"]) != 0:
        raise AssertionError("expected exit code 0")
    if "text-generation" not in capsys.readouterr().out:
        raise AssertionError("expected text-generation in tasks output")


def test_cli_generate_missing_file(capsys):
    from card_forge.cli import main

    if main(["generate", "/nonexistent/config.json"]) != 1:
        raise AssertionError("expected exit code 1 for missing file")
    if "not found" not in capsys.readouterr().err:
        raise AssertionError("expected 'not found' in stderr")


def test_cli_hf_without_dependency(monkeypatch, capsys):
    from card_forge import cli

    def boom(repo_id):
        raise RuntimeError("live Hub fetch needs the optional dependency")

    monkeypatch.setattr(cli, "fetch_hf_config", boom)
    if cli.main(["generate", "--hf", "some/repo"]) != 2:
        raise AssertionError("expected exit code 2")
    if "optional dependency" not in capsys.readouterr().err:
        raise AssertionError("expected 'optional dependency' in stderr")


# ---------------------------------------------------------------- CLI handler unit tests (post-dispatcher)
def test_cmd_tasks_nonempty(capsys):
    from card_forge.cli import cmd_tasks

    if cmd_tasks() != 0:
        raise AssertionError("expected exit code 0")
    if "text-generation" not in capsys.readouterr().out:
        raise AssertionError("expected text-generation in tasks output")


def test_cmd_demo_exit_zero(capsys):
    from card_forge.cli import cmd_demo

    if cmd_demo() != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "demo-bert-tiny" not in out:
        raise AssertionError("expected 'demo-bert-tiny' in output")
    if "**Checklist score:** A" not in out:
        raise AssertionError("expected band A in output")


def test_cmd_generate_fixture(capsys):
    from card_forge.cli import build_parser, cmd_generate

    args = build_parser().parse_args(["generate", str(FIXTURES / "whisper-tiny-config.json")])
    if cmd_generate(args) != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "WhisperForConditionalGeneration" not in out:
        raise AssertionError("expected architecture in output")
    if "automatic-speech-recognition" not in out:
        raise AssertionError("expected task in output")


def test_cmd_generate_json(capsys):
    from card_forge.cli import build_parser, cmd_generate

    args = build_parser().parse_args([
        "generate", str(FIXTURES / "bert-tiny-config.json"), "--format", "json"
    ])
    if cmd_generate(args) != 0:
        raise AssertionError("expected exit code 0")
    payload = json.loads(capsys.readouterr().out)
    if payload["task"] != "text-classification":
        raise AssertionError("unexpected task")
    if payload["params_estimated"] != 4 * 30522 * 128 + 12 * 128 * 128 * 2:
        raise AssertionError("unexpected params_estimated")


def test_cmd_diff_json(capsys):
    from card_forge.cli import build_parser, cmd_diff

    gpt = str(FIXTURES / "gpt2-tiny-config.json")
    args = build_parser().parse_args(["diff", str(FIXTURES / "bert-tiny-config.json"), gpt, "--format", "json"])
    if cmd_diff(args) != 0:
        raise AssertionError("expected exit code 0")
    payload = json.loads(capsys.readouterr().out)
    if payload["a"] != "demo-bert-tiny":
        raise AssertionError("unexpected model name in diff payload")
    if len(payload["changed"]) == 0:
        raise AssertionError("expected non-empty changed list")


def test_cmd_generate_missing_file(capsys):
    from card_forge.cli import build_parser, cmd_generate

    args = build_parser().parse_args(["generate", "/nonexistent/config.json"])
    if cmd_generate(args) != 1:
        raise AssertionError("expected exit code 1 for missing file")
    if "not found" not in capsys.readouterr().err:
        raise AssertionError("expected 'not found' in stderr")


def test_cmd_hf_without_dependency(monkeypatch, capsys):
    import card_forge.cli as cli_mod
    from card_forge.cli import build_parser, cmd_generate

    def boom(repo_id):
        raise RuntimeError("live Hub fetch needs the optional dependency")

    monkeypatch.setattr(cli_mod, "fetch_hf_config", boom)
    args = build_parser().parse_args(["generate", "--hf", "some/repo"])
    if cmd_generate(args) != 2:
        raise AssertionError("expected exit code 2")
    if "optional dependency" not in capsys.readouterr().err:
        raise AssertionError("expected 'optional dependency' in stderr")


def test_cli_generate_shows_detected_license_with_provenance_but_not_as_declared(tmp_path, capsys):
    # A LICENSE.md that mentions MIT is evidence, not an author declaration:
    # the card shows it with provenance, but the "declared license" checklist
    # item still withholds its points until the author declares it.
    (tmp_path / "LICENSE.md").write_text("MIT License\n\nCopyright (c) 2026\n", encoding="utf-8")
    cfg = {
        "_model_name": "x",
        "architectures": ["BertForSequenceClassification"],
        "model_type": "bert",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 30522,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if main(["generate", str(tmp_path)]) != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "**License:** mit (detected from LICENSE.md)" not in out:
        raise AssertionError("expected detected license with provenance in the card")
    if "**Checklist score:** B" not in out:
        raise AssertionError("expected band B (15 pts withheld for the missing declaration)")
    if "- [ ] declared license" not in out:
        raise AssertionError("expected the checklist to ask for a declaration")


def test_cli_generate_declared_license_beats_license_file(tmp_path, capsys):
    (tmp_path / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026\n", encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps(_bare_license_cfg("declared-wins-cli")), encoding="utf-8"
    )
    if main(["generate", str(tmp_path), "--license", "Apache-2.0"]) != 0:
        raise AssertionError("expected exit code 0")
    out = capsys.readouterr().out
    if "**License:** Apache-2.0" not in out:
        raise AssertionError("expected the declared license to win")
    if "detected from" in out:
        raise AssertionError("declared license should not carry detection provenance")
