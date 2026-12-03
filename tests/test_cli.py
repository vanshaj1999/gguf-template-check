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
    assert len(res["conversations"]) == 12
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


def test_missing_model_argument_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2
