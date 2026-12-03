"""Offline tests for local model discovery and base detection."""

from pathlib import Path

from conftest import write_gguf

from gguf_template_check import local
from gguf_template_check.gguf import local_template, read_metadata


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
