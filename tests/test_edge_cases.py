"""Offline tests for the edge cases a review found: bases, fixes, damaged files, errors, caching."""

import struct

import pytest
from conftest import gguf_string, make_gguf, write_gguf
from mcp.server.mcpserver.exceptions import ToolError

from gguf_template_check import check, gguf, hub, local, server, server_check
from gguf_template_check.check import CheckError, _build_result, check_model, official_template
from gguf_template_check.gguf import read_metadata
from gguf_template_check.render import CHECK_SCENARIOS

OLD = "{% for m in messages %}{{ m.content }}{% endfor %}"
NEW = "<s>{% for m in messages %}{{ m.content }}{% endfor %}"


def two_versions(base):
    return ([{"sha": "a" * 40, "date": "2026-01-01", "template": OLD},
             {"sha": "b" * 40, "date": "2026-01-02", "template": NEW}], "", "")


@pytest.fixture
def official(monkeypatch):
    monkeypatch.setattr(check, "_official", two_versions)


def test_hub_listing_beats_a_parent_base_in_the_metadata(tmp_path, monkeypatch):
    snap = tmp_path / "models--Qwen--Qwen3-8B-GGUF" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    path = write_gguf(snap / "Qwen3-8B-Q4_K_M.gguf", base="https://huggingface.co/Qwen/Qwen3-8B-Base")
    monkeypatch.setattr(local, "_hub_bases", lambda repo: ["Qwen/Qwen3-8B"])
    assert local.detect_base(path, read_metadata(path)) == ("Qwen/Qwen3-8B-GGUF", "Qwen/Qwen3-8B")


def test_source_repo_beats_base_model_in_the_metadata(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(make_gguf([
        ("general.base_model.0.repo_url", 8, gguf_string("https://huggingface.co/Qwen/Qwen3-8B-Base")),
        ("general.source.repo_url", 8, gguf_string("https://huggingface.co/Qwen/Qwen3-8B")),
    ]))
    assert local.detect_base(path, read_metadata(path), online=False) == (None, "Qwen/Qwen3-8B")


def test_fix_command_quotes_the_path_and_keeps_the_base(tmp_path, official):
    path = write_gguf(tmp_path / "my model.gguf", template=OLD)
    res = check_model(str(path), base="Test/Base-Model")
    assert res["verdict"] == "out_of_date"
    assert res["base_from"] == "argument"
    assert res["fix"][0] == f"gguf-template-check '{path}' --base Test/Base-Model --save chat_template.jinja"


def test_no_fix_when_the_file_works_where_the_official_one_fails(monkeypatch):
    official_tpl = ("{% for m in messages %}{% if m.content is none %}{{ raise_exception('null') }}"
                    "{% endif %}{{ m.content }}{% endfor %}")
    file_tpl = "{% for m in messages %}{{ m.content or '' }}{% endfor %}"
    monkeypatch.setattr(check, "_official",
                        lambda base: ([{"sha": "c" * 40, "date": "2026-01-01", "template": official_tpl}], "", ""))
    res = _build_result("x/y-GGUF", "x/y", file_tpl, "", "")
    rows = {c["name"]: c["status"] for c in res["conversations"]}
    assert rows["null_content_call"] == "works (official one fails)"
    assert res["verdict"] == "edited"
    assert res["fix"] == []
    assert any("uploader probably fixed bugs" in p for p in res["problems"])


def test_no_fix_for_whitespace_only(official):
    res = _build_result("x/y-GGUF", "x/y", "<s>{% for m in messages %} {{ m.content }}{% endfor %}", "", "")
    assert res["verdict"] == "whitespace_only"
    assert res["fix"] == []


def test_server_rows_where_the_official_template_fails_are_not_faults(monkeypatch):
    def has_system(sc):
        return any(m["role"] == "system" for m in sc["messages"])

    refs = {n: ("ERROR: TemplateError: no system role" if has_system(sc) else "p")
            for n, sc in CHECK_SCENARIOS.items()}
    monkeypatch.setattr(server_check, "_versions_with_renders", lambda base: ([{"renders": refs}], "", ""))

    def fake_apply(url, body):
        if any(m["role"] == "system" for m in body["messages"]):
            return 400, {"error": {"message": "System role not supported"}}
        return 200, {"prompt": "p"}

    monkeypatch.setattr(server_check, "_apply", fake_apply)
    rows, problems = server_check._engine_conversations("http://127.0.0.1:1", "x/y")
    statuses = {r["name"]: r["status"] for r in rows}
    assert statuses["system"] == "official template fails here too"
    assert all(s in server_check.NOT_A_FAULT for s in statuses.values())
    assert problems == []


def test_old_gguf_version_is_refused(tmp_path):
    path = tmp_path / "v1.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<I", 1) + b"\0" * 64)
    with pytest.raises(ValueError, match="version 1"):
        read_metadata(path)


def test_damaged_length_stops_at_the_header_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf, "MAX_HEADER", 1 << 20)
    path = tmp_path / "damaged.gguf"
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 40))
        f.truncate(16 << 20)
    with pytest.raises(ValueError, match="probably damaged"):
        read_metadata(path)


def test_official_template_keeps_an_existing_file(tmp_path, official):
    target = tmp_path / "chat_template.jinja"
    target.write_text("my edits")
    with pytest.raises(CheckError, match="already exists"):
        official_template("x/y", str(target), overwrite=False)
    assert target.read_text() == "my edits"
    official_template("x/y", str(target), overwrite=True)
    assert target.read_text() == NEW


def test_mcp_tools_pass_on_the_reason_for_other_errors():
    def boom():
        raise FileNotFoundError("no such folder: /nope")

    with pytest.raises(ToolError, match="FileNotFoundError: no such folder"):
        server._guard(boom)


def test_files_at_a_commit_are_cached_across_runs(monkeypatch):
    calls = []

    def fake_get(url):
        calls.append(url)
        return (404, b"", {}) if url.endswith("missing.jinja") else (200, b"template text", {})

    monkeypatch.setattr(hub, "_get", fake_get)
    sha = "d" * 40
    assert hub.raw_file("x/y", sha, "tokenizer_config.json") == "template text"
    assert hub.raw_file("x/y", sha, "tokenizer_config.json") == "template text"
    assert hub.raw_file("x/y", sha, "missing.jinja") is None
    assert hub.raw_file("x/y", sha, "missing.jinja") is None
    assert len(calls) == 2


def test_server_errors_and_main_are_never_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(hub, "_get", lambda url: calls.append(url) or (401, b"", {}))
    sha = "e" * 40
    hub.raw_file("x/gated", sha, "tokenizer_config.json")
    hub.raw_file("x/gated", sha, "tokenizer_config.json")
    hub.raw_file("x/y", "main", "tokenizer_config.json")
    hub.raw_file("x/y", "main", "tokenizer_config.json")
    assert len(calls) == 4


def test_an_empty_history_is_not_cached(monkeypatch):
    answers = [([], "", ""), two_versions("x/y")]
    monkeypatch.setattr(check, "official_versions", lambda base, cache=False: answers.pop(0))
    check._official_cache.pop("x/retry", None)
    assert check._official("x/retry")[0] == []
    assert len(check._official("x/retry")[0]) == 2
