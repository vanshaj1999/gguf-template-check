"""Offline tests for local model discovery, base detection and the bulk check."""

from pathlib import Path

import pytest
from conftest import write_gguf

from gguf_template_check import check as check_mod
from gguf_template_check import local
from gguf_template_check.gguf import local_template, read_metadata

OLD = "{% for m in messages %}{{ m.content }}{% endfor %}"
NEW = "<s>{% for m in messages %}{{ m.content }}{% endfor %}"


def two_versions(base):
    return ([{"sha": "a" * 40, "date": "2026-01-01", "template": OLD},
             {"sha": "b" * 40, "date": "2026-01-02", "template": NEW}], "", "")


@pytest.fixture
def scan(monkeypatch):
    calls = []
    monkeypatch.setattr(local, "_hub_bases", lambda repo: calls.append(repo) or (
        ["Test/Base-Model"] if repo.endswith("-GGUF") else []))
    monkeypatch.setattr(check_mod, "_official", two_versions)
    return calls


def _lm_studio(tmp_path, name):
    root = tmp_path / "models" / "pub" / name
    root.mkdir(parents=True)
    return root


def test_read_metadata_skips_arrays(tmp_path):
    path = write_gguf(tmp_path / "tiny.gguf", array=True,
                      base="https://huggingface.co/Qwen/Qwen3-8B")
    meta = read_metadata(path)
    assert "tokenizer.ggml.token_type" not in meta
    assert meta["general.base_model.0.repo_url"] == "https://huggingface.co/Qwen/Qwen3-8B"
    assert meta["tokenizer.chat_template"] == "{{ messages[0].content }}"
    assert local_template(path) == "{{ messages[0].content }}"


def test_detect_base_from_metadata(tmp_path):
    path = write_gguf(tmp_path / "tiny.gguf", base="https://huggingface.co/Qwen/Qwen3-8B")
    assert local.detect_base(path, read_metadata(path)) == (None, "Qwen/Qwen3-8B")


def test_detect_base_accepts_bare_repo_id(tmp_path):
    path = write_gguf(tmp_path / "tiny.gguf", base="mistralai/Mistral-7B-Instruct-v0.3")
    _, base = local.detect_base(path, read_metadata(path))
    assert base == "mistralai/Mistral-7B-Instruct-v0.3"


def test_detect_base_lm_studio_layout(tmp_path, monkeypatch):
    root = tmp_path / "models" / "lmstudio-community" / "Mistral-7B-Instruct-v0.3-GGUF"
    root.mkdir(parents=True)
    path = write_gguf(root / "model.gguf")
    monkeypatch.setattr(local, "_hub_bases", lambda repo: ["mistralai/Mistral-7B-Instruct-v0.3"])
    assert local.detect_base(path, read_metadata(path)) == (
        "lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF", "mistralai/Mistral-7B-Instruct-v0.3")


def test_detect_base_hf_cache_layout(tmp_path, monkeypatch):
    root = tmp_path / "models--Qwen--Qwen3-8B-GGUF" / "snapshots" / "abc123"
    root.mkdir(parents=True)
    path = write_gguf(root / "Qwen3-8B-Q4_K_M.gguf")
    monkeypatch.setattr(local, "_hub_bases", lambda repo: ["Qwen/Qwen3-8B"])
    assert local.detect_base(path, read_metadata(path)) == ("Qwen/Qwen3-8B-GGUF", "Qwen/Qwen3-8B")


def test_detect_base_without_hints_returns_none(tmp_path):
    path = write_gguf(tmp_path / "tiny.gguf")
    assert local.detect_base(path, read_metadata(path), online=True) == (None, None)


def test_find_local_models_skips_shards_and_mmproj(tmp_path):
    good = write_gguf(tmp_path / "Qwen3-8B-Q4_K_M.gguf")
    write_gguf(tmp_path / "Model-00001-of-00003.gguf")
    (tmp_path / "Model-00002-of-00003.gguf").write_bytes(b"junk")
    (tmp_path / "mmproj-Qwen3-8B.gguf").write_bytes(b"junk")
    (tmp_path / "notes.txt").write_text("x")
    res = local.find_local_models(str(tmp_path))
    assert res["searched"] == [str(tmp_path)]
    assert [Path(m["path"]).name for m in res["models"]] == ["Model-00001-of-00003.gguf",
                                                             "Qwen3-8B-Q4_K_M.gguf"]
    assert res["models"][1]["size_gb"] == round(good.stat().st_size / 2**30, 2)
    assert res["models"][1]["has_template"] is True
    assert res["skipped"] == {"shard": 1, "mmproj": 1, "unreadable": 0, "beyond_max_files": 0}


def test_find_local_models_reports_unreadable_files(tmp_path):
    (tmp_path / "broken.gguf").write_bytes(b"not a gguf at all")
    res = local.find_local_models(str(tmp_path))
    assert res["models"] == []
    assert res["skipped"]["unreadable"] == 1


def test_find_local_models_does_not_follow_symlink_loops(tmp_path):
    write_gguf(tmp_path / "tiny.gguf")
    (tmp_path / "loop").symlink_to(tmp_path)
    res = local.find_local_models(str(tmp_path))
    assert len(res["models"]) == 1


def test_find_local_models_respects_the_file_limit(tmp_path):
    for i in range(4):
        write_gguf(tmp_path / f"model{i}.gguf")
    res = local.find_local_models(str(tmp_path), max_files=2)
    assert len(res["models"]) == 2
    assert res["skipped"]["beyond_max_files"] == 2


def test_check_local_models_checks_each_file(tmp_path, scan):
    root = _lm_studio(tmp_path, "Repo-GGUF")
    write_gguf(root / "old.gguf", template=OLD)
    write_gguf(root / "new.gguf", template=NEW)
    write_gguf(tmp_path / "mystery.gguf")
    res = local.check_local_models(str(tmp_path))
    assert res["searched"] == [str(tmp_path)]
    verdicts = {Path(r["path"]).name: r["verdict"] for r in res["results"]}
    assert verdicts == {"old.gguf": "out_of_date", "new.gguf": "up_to_date"}
    old = next(r for r in res["results"] if r["verdict"] == "out_of_date")
    assert old["base_model"] == "Test/Base-Model"
    assert old["matches_official_from"] == "2026-01-01"
    assert old["causes"], "a file with different prompts carries its plain causes"
    new = next(r for r in res["results"] if r["verdict"] == "up_to_date")
    assert new["causes"] == []
    assert [Path(e["path"]).name for e in res["errors"]] == ["mystery.gguf"]
    assert "No base model found" in res["errors"][0]["error"]
    assert "--base" in res["errors"][0]["error"]
    assert res["summary"] == "1 of 2 models are out of date or edited."
    assert scan.count("pub/Repo-GGUF") == 1


def test_check_local_models_once_per_hub_repo(tmp_path, scan):
    root = _lm_studio(tmp_path, "Repo-GGUF")
    for i in range(3):
        write_gguf(root / f"q{i}.gguf", template=OLD)
    res = local.check_local_models(str(tmp_path))
    assert len(res["results"]) == 3
    assert scan.count("pub/Repo-GGUF") == 1


def test_check_local_models_all_good(tmp_path, scan):
    root = _lm_studio(tmp_path, "Repo-GGUF")
    write_gguf(root / "new.gguf", template=NEW)
    res = local.check_local_models(str(tmp_path))
    assert res["summary"] == "All 1 model is up to date."
    assert res["errors"] == []


def test_check_local_models_reports_its_errors_and_moves_on(tmp_path, scan):
    root = _lm_studio(tmp_path, "Repo-GGUF")
    write_gguf(root / "good.gguf", template=NEW)
    (tmp_path / "broken.gguf").write_bytes(b"not a gguf")
    res = local.check_local_models(str(tmp_path))
    assert len(res["results"]) == 1
    assert res["skipped"]["unreadable"] == 1
    assert res["summary"] == "All 1 model is up to date."


def test_publisher_repo_folders_are_confirmed_by_the_hub_anywhere(tmp_path, monkeypatch):
    folder = tmp_path / "my-models" / "lmstudio-community" / "Qwen3-8B-GGUF"
    folder.mkdir(parents=True)
    path = write_gguf(folder / "Qwen3-8B-Q4_K_M.gguf")
    asked = []
    monkeypatch.setattr(local, "_hub_bases", lambda repo: asked.append(repo) or (
        ["Qwen/Qwen3-8B"] if repo == "lmstudio-community/Qwen3-8B-GGUF" else []))
    assert local.detect_base(path, read_metadata(path)) == ("lmstudio-community/Qwen3-8B-GGUF", "Qwen/Qwen3-8B")
    assert local.detect_base(path, read_metadata(path), online=False) == (None, None)
    assert asked == ["lmstudio-community/Qwen3-8B-GGUF"]


def test_folders_not_named_like_a_gguf_repo_are_never_sent_to_the_hub(tmp_path, monkeypatch):
    folder = tmp_path / "alice" / "models"
    folder.mkdir(parents=True)
    path = write_gguf(folder / "foo.gguf")
    monkeypatch.setattr(local, "_hub_bases", lambda repo: pytest.fail(f"asked the Hub about {repo}"))
    assert local.detect_base(path, read_metadata(path)) == (None, None)


def test_one_failing_file_never_stops_the_scan(tmp_path, monkeypatch, scan):
    root = tmp_path / "models" / "pub" / "Repo-GGUF"
    root.mkdir(parents=True)
    write_gguf(root / "a.gguf", template=OLD)
    write_gguf(root / "b.gguf", template=OLD)
    real = local.detect_base

    def flaky(path, *args, **kwargs):
        if Path(path).name == "a.gguf" and kwargs.get("online"):
            raise RuntimeError("gave up on https://huggingface.co/api/models/pub/Repo-GGUF")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(local, "detect_base", flaky)
    res = local.check_local_models(str(tmp_path / "models"))
    assert [Path(e["path"]).name for e in res["errors"]] == ["a.gguf"]
    assert [Path(r["path"]).name for r in res["results"]] == ["b.gguf"]
