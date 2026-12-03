"""Offline CLI tests with the Hub calls monkeypatched."""

import json

import pytest

from gguf_template_check import check as check_mod
from gguf_template_check import cli

OLD = "{{ messages[0].content }}"
CURRENT = "{% if tools %}{{ tools | tojson }}{% endif %}{{ messages[0].content }}"


def fake_official(base):
    versions = [
        {"sha": "old", "date": "2026-01-01", "template": OLD},
        {"sha": "new", "date": "2026-01-02", "template": CURRENT},
    ]
    return versions, "", ""


@pytest.fixture
def hub(monkeypatch):
    monkeypatch.setattr(check_mod, "_hub_template",
                        lambda repo: (OLD, "", "<|im_end|>", ["Qwen/Qwen3-8B"]))
    monkeypatch.setattr(check_mod, "_official", fake_official)


def test_json_output_has_every_key(hub, capsys):
    code = cli.main(["Test/Model-GGUF", "--json"])
    res = json.loads(capsys.readouterr().out)
    assert code == 1
    assert res["model"] == "Test/Model-GGUF"
    assert res["base_model"] == "Qwen/Qwen3-8B"
    assert res["verdict"] == "out_of_date"
    assert res["matches_official_from"] == "2026-01-01"
    assert res["current_official_from"] == "2026-01-02"
    assert res["official_versions"] == 2
    assert len(res["conversations"]) == 17
    assert res["conversations"][0]["name"] == "plain"
    assert res["conversations"][0]["label"] == "plain question"
    assert res["fix"][0] == "gguf-template-check Test/Model-GGUF --save chat_template.jinja"
    assert res["summary"].startswith("It builds the same prompt as the official template from")


def test_default_output_matches_the_old_checker(hub, capsys):
    code = cli.main(["Test/Model-GGUF"])
    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("Checking  Test/Model-GGUF\nBase      Qwen/Qwen3-8B\n"
                          "Official  2 template version(s), the current one from 2026-01-02\n\n"
                          "Result    OUT OF DATE. It matches the official template from 2026-01-01.\n")
    assert "Test conversation" in out
    assert "\nFix       Use the official template instead of the one inside the file:" in out


def test_up_to_date_exits_zero(hub, monkeypatch, capsys):
    monkeypatch.setattr(check_mod, "_hub_template",
                        lambda repo: (CURRENT, "", "<|im_end|>", ["Qwen/Qwen3-8B"]))
    assert cli.main(["Test/Model-GGUF"]) == 0


def test_check_error_exits_two(hub, capsys):
    code = cli.main(["/nonexistent/no-such-file.gguf"])
    captured = capsys.readouterr()
    assert code == 2
    assert "No such file" in captured.err
    assert captured.out == ""


def test_diff_prints_a_unified_diff(hub, capsys):
    code = cli.main(["Test/Model-GGUF", "--diff", "tools"])
    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("Diff      tool definitions\nStatus    TOOLS DROPPED")
    assert "conversation" not in out.split("\n")[0]


def test_diff_rejects_an_unknown_conversation(hub, capsys):
    code = cli.main(["Test/Model-GGUF", "--diff", "nonsense"])
    captured = capsys.readouterr()
    assert code == 2
    assert "Unknown conversation" in captured.err


def test_list_local_json(tmp_path, capsys):
    from conftest import write_gguf
    write_gguf(tmp_path / "tiny.gguf")
    code = cli.main(["--list-local", str(tmp_path), "--json"])
    res = json.loads(capsys.readouterr().out)
    assert code == 0
    assert res["searched"] == [str(tmp_path)]
    assert len(res["models"]) == 1


def _scan_tree(tmp_path, monkeypatch):
    from conftest import write_gguf

    from gguf_template_check import local

    monkeypatch.setattr(check_mod, "_official", fake_official)
    root = tmp_path / "models" / "pub" / "Repo-GGUF"
    root.mkdir(parents=True)
    write_gguf(root / "old.gguf", template=OLD)
    write_gguf(root / "new.gguf", template=CURRENT)
    write_gguf(tmp_path / "mystery.gguf")
    calls = []
    monkeypatch.setattr(local, "_hub_bases", lambda repo: calls.append(repo) or (
        ["Test/Base-Model"] if repo.endswith("-GGUF") else []))
    return calls


def test_check_local_table_and_exit_code(tmp_path, monkeypatch, capsys):
    calls = _scan_tree(tmp_path, monkeypatch)
    code = cli.main(["--check-local", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert out.startswith("Searched:\n")
    assert "out of date      2026-01-01" in out
    assert "mystery.gguf" in out and "--base" in out
    assert out.endswith("1 of 2 models are out of date or edited.\n")
    assert calls.count("pub/Repo-GGUF") == 1


def test_check_local_json(tmp_path, monkeypatch, capsys):
    _scan_tree(tmp_path, monkeypatch)
    code = cli.main(["--check-local", str(tmp_path), "--json"])
    res = json.loads(capsys.readouterr().out)
    assert code == 1
    assert res["summary"] == "1 of 2 models are out of date or edited."
    assert len(res["results"]) == 2 and len(res["errors"]) == 1
    assert set(res["results"][0]) == {"path", "base_model", "verdict", "matches_official_from", "causes"}


def test_check_local_exits_zero_when_all_good(tmp_path, monkeypatch, capsys):
    from conftest import write_gguf

    from gguf_template_check import local

    root = tmp_path / "models" / "pub" / "Repo-GGUF"
    root.mkdir(parents=True)
    write_gguf(root / "new.gguf", template=CURRENT)
    monkeypatch.setattr(check_mod, "_official", fake_official)
    monkeypatch.setattr(local, "_hub_bases", lambda repo: ["Test/Base-Model"])
    code = cli.main(["--check-local", str(tmp_path)])
    assert code == 0
    assert capsys.readouterr().out.endswith("All 1 model is up to date.\n")


def test_fix_writes_a_fixed_copy_next_to_the_source(tmp_path, monkeypatch, capsys):
    from conftest import write_gguf

    from gguf_template_check.gguf import local_template

    src = write_gguf(tmp_path / "model.gguf", template=OLD,
                     base="https://huggingface.co/Test/Base-Model")
    monkeypatch.setattr(check_mod, "_official", fake_official)
    code = cli.main([str(src), "--fix"])
    out = capsys.readouterr().out
    fixed = tmp_path / "model-fixed.gguf"
    assert code == 0
    assert fixed.is_file()
    assert local_template(fixed) == CURRENT
    assert f"Copy      {fixed}" in out
    assert "Result    the copy is up to date" in out


def test_fix_json_with_an_explicit_output(tmp_path, monkeypatch, capsys):
    from conftest import write_gguf

    src = write_gguf(tmp_path / "model.gguf", template=OLD,
                     base="https://huggingface.co/Test/Base-Model")
    monkeypatch.setattr(check_mod, "_official", fake_official)
    out = tmp_path / "elsewhere" / "fixed.gguf"
    out.parent.mkdir()
    code = cli.main([str(src), "--fix", "--output", str(out), "--json"])
    res = json.loads(capsys.readouterr().out)
    assert code == 0
    assert res["output"] == str(out)
    assert res["verdict_after"] == "up_to_date"
    assert set(res) == {"source", "output", "base_model", "verdict_before", "official_from", "verdict_after",
                        "notes"}


def test_fix_rejects_a_repo_id(capsys):
    code = cli.main(["Test/Model-GGUF", "--fix"])
    captured = capsys.readouterr()
    assert code == 2
    assert "local .gguf" in captured.err
    assert captured.out == ""


def test_missing_model_argument_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
