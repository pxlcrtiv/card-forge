"""Model identity: one owner for 'what model is this?'."""

from __future__ import annotations

import json
import sys
import types
from importlib.machinery import ModuleSpec

import pytest

from card_forge.cli import fetch_hf_config, load_config, main
from card_forge.core import facts_from
from card_forge.diff import diff_configs, normalize_config
from card_forge.generate import generate_card

BERT_CONFIG = {
    "architectures": ["BertForSequenceClassification"],
    "model_type": "bert",
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "vocab_size": 30522,
    "num_labels": 2,
}


def write_model_dir(path, config):
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return path


def test_generate_from_model_dir_without_model_name_uses_directory_name(tmp_path, capsys):
    model_dir = write_model_dir(tmp_path / "my-model", BERT_CONFIG)
    assert main(["generate", str(model_dir)]) == 0
    out = capsys.readouterr().out
    assert "# my-model" in out
    assert "# config" not in out


def test_load_config_does_not_inject_private_model_name(tmp_path):
    model_dir = write_model_dir(tmp_path / "my-model", BERT_CONFIG)
    loaded = load_config(model_dir)
    assert "_model_name" not in loaded
    assert loaded["architectures"] == ["BertForSequenceClassification"]
    assert loaded["hidden_size"] == 128


def test_generate_card_from_loaded_dir_names_after_directory(tmp_path):
    model_dir = write_model_dir(tmp_path / "my-model", BERT_CONFIG)
    result = generate_card(load_config(model_dir))
    assert result.name == "my-model"
    assert "# my-model" in result.markdown


def test_facts_from_uses_loaded_source_name(tmp_path):
    model_dir = write_model_dir(tmp_path / "my-model", BERT_CONFIG)
    assert facts_from(load_config(model_dir), None, None, None, None).name == "my-model"


def test_generate_from_bare_config_json_in_model_dir_uses_directory_name(tmp_path, capsys):
    model_dir = write_model_dir(tmp_path / "my-model", BERT_CONFIG)
    assert main(["generate", str(model_dir / "config.json")]) == 0
    assert "# my-model" in capsys.readouterr().out


def test_fetch_hf_config_names_repo_leaf_without_private_key(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(BERT_CONFIG), encoding="utf-8")
    fake = types.ModuleType("huggingface_hub")
    fake.hf_hub_download = lambda repo_id, filename: str(config_path)
    fake.__spec__ = ModuleSpec("huggingface_hub", loader=None)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)

    loaded = fetch_hf_config("org/my-model")
    assert "_model_name" not in loaded
    assert loaded.source_name == "my-model"
    assert generate_card(loaded).name == "my-model"


def test_generate_from_dir_uses_config_name_when_present(tmp_path, capsys):
    model_dir = write_model_dir(tmp_path / "my-model", {**BERT_CONFIG, "_model_name": "explicit-name"})
    assert main(["generate", str(model_dir)]) == 0
    assert "# explicit-name" in capsys.readouterr().out


def test_generate_name_flag_beats_config_and_source(tmp_path, capsys):
    model_dir = write_model_dir(tmp_path / "my-model", {**BERT_CONFIG, "_model_name": "explicit-name"})
    assert main(["generate", str(model_dir), "--name", "cli-name"]) == 0
    assert "# cli-name" in capsys.readouterr().out


def test_diff_names_from_directories_when_configs_have_no_model_name(tmp_path, capsys):
    a = write_model_dir(tmp_path / "a-model", {**BERT_CONFIG, "hidden_size": 128})
    b = write_model_dir(tmp_path / "b-model", {**BERT_CONFIG, "hidden_size": 256})
    assert main(["diff", str(a), str(b), "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["a"] == "a-model"
    assert payload["b"] == "b-model"
    assert payload["changed"]["hidden_size"] == {"old": 128, "new": 256}


def test_diff_direct_dicts_without_model_name_use_side_labels():
    d = diff_configs({"hidden_size": 128}, {"hidden_size": 256})
    assert d.a_name == "a"
    assert d.b_name == "b"


def test_normalize_config_drops_identity_keys_but_not_other_metadata():
    # Only identity is non-configuration; an unrelated underscore key is data.
    assert normalize_config({"_model_name": "x", "_ignored": 0, "a": 1}) == {
        "a": 1,
        "_ignored": 0,
    }


def test_generate_from_relative_dot_target_uses_directory_name(tmp_path, monkeypatch, capsys):
    model_dir = write_model_dir(tmp_path / "relative-dot-model", BERT_CONFIG)
    monkeypatch.chdir(model_dir)
    assert main(["generate", "."]) == 0
    out = capsys.readouterr().out
    assert "# relative-dot-model" in out
    assert "# unnamed-model" not in out


def test_generate_from_parent_dotdot_target_uses_parent_directory_name(tmp_path, monkeypatch, capsys):
    model_dir = write_model_dir(tmp_path / "parent-dotdot-model", BERT_CONFIG)
    child = model_dir / "child"
    child.mkdir()
    monkeypatch.chdir(child)
    assert main(["generate", ".."]) == 0
    out = capsys.readouterr().out
    assert "# parent-dotdot-model" in out
    assert "# .." not in out


def test_load_config_strips_only_trailing_config_suffix(tmp_path):
    path = tmp_path / "a-config-b-config.json"
    path.write_text(json.dumps(BERT_CONFIG), encoding="utf-8")
    assert load_config(path).source_name == "a-config-b"
    assert generate_card(load_config(path)).name == "a-config-b"


def test_generate_from_parent_relative_config_json_uses_model_directory_name(
    tmp_path, monkeypatch, capsys
):
    # "../config.json" from inside a subdirectory of the model still points at
    # the model's config.json; the title must name that real directory, not "..".
    model_dir = write_model_dir(tmp_path / "relative-dotdot-file-model", BERT_CONFIG)
    work = model_dir / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert main(["generate", "../config.json"]) == 0
    out = capsys.readouterr().out
    assert "# relative-dotdot-file-model" in out
    assert "# .." not in out


@pytest.mark.parametrize("relative_path", ["config.json", "./config.json"])
def test_generate_from_bare_relative_config_json_in_model_dir_uses_directory_name(
    tmp_path, monkeypatch, capsys, relative_path
):
    model_dir = write_model_dir(tmp_path / "bare-relative-config-model", BERT_CONFIG)
    monkeypatch.chdir(model_dir)
    assert main(["generate", relative_path]) == 0
    out = capsys.readouterr().out
    assert "# bare-relative-config-model" in out
    assert "# config" not in out
