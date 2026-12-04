"""Offline tests for official templates outside the repo root and the reasons when none is found."""

import json

import pytest

from gguf_template_check import check, templates
from gguf_template_check.check import CheckError, no_template_reason, official_template

JINJA = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
COMMITS = [{"id": "a" * 40, "date": "2026-12-03T02:45:00"}]


def _hub(monkeypatch, files, info=None, status=200):
    store = {f: JINJA if f.endswith(".jinja") else json.dumps({"eos_token": "<|im_end|>"}) for f in files}
    monkeypatch.setattr(templates, "commits", lambda repo, cache=True: COMMITS)
    monkeypatch.setattr(templates, "raw_file", lambda repo, rev, path, cache=True: store.get(path))
    answer = (status, info if info is not None else {"siblings": [{"rfilename": f} for f in files]})
    monkeypatch.setattr(templates, "repo_info", lambda repo: answer)
    monkeypatch.setattr(check, "repo_info", lambda repo: answer)
    check._official_cache.clear()


def test_template_in_a_compat_folder_is_found_with_a_note(monkeypatch):
    _hub(monkeypatch, ["tokenizer_config.json", "encoding_qwen4.py", "tokenizer-compat/chat_template.jinja",
                       "tokenizer-compat/tokenizer_config.json"])
    res = official_template("Qwen/Qwen4-35B-A3B")
    assert res["template"] == JINJA
    assert res["path"] == "tokenizer-compat/chat_template.jinja"
    assert "tokenizer-compat/" in res["note"] and "encoding_qwen4.py" in res["note"]


def test_root_template_has_no_note(monkeypatch):
    _hub(monkeypatch, ["chat_template.jinja", "tokenizer_config.json"])
    res = official_template("Some/Model")
    assert res["path"] == "chat_template.jinja" and res["note"] == ""


def test_folder_with_a_jinja_file_wins():
    files = ["original/tokenizer_config.json", "tokenizer-compat/chat_template.jinja"]
    assert templates.template_folders(files) == ["tokenizer-compat/", "original/"]


def test_check_result_carries_the_note(monkeypatch):
    _hub(monkeypatch, ["encoding_qwen4.py", "tokenizer-compat/chat_template.jinja"])
    res = check._build_result("x/y-GGUF", "Qwen/Qwen4-35B-A3B", JINJA, "", "<|im_end|>")
    assert res["verdict"] == "up_to_date"
    assert res["official_template_path"] == "tokenizer-compat/chat_template.jinja"
    assert "Python code" in res["official_note"]


@pytest.mark.parametrize("info, status, token, expect", [
    ({"gated": "auto", "siblings": []}, 200, False, "is gated. Accept its terms"),
    ({"gated": "manual", "siblings": []}, 200, True, "your HF_TOKEN can't read its files"),
    ({}, 401, False, "Could not find"),
    ({"siblings": [{"rfilename": "config.json"}]}, 200, False, "pretrained base model"),
    ({"siblings": [{"rfilename": "encoding/encoding_dsv4.py"}]}, 200, False, "Python code (encoding/"),
])
def test_no_template_reasons(monkeypatch, info, status, token, expect):
    _hub(monkeypatch, [], info=info, status=status)
    if token:
        monkeypatch.setenv("HF_TOKEN", "hf_test")
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    assert expect in no_template_reason("Org/Model")
    with pytest.raises(CheckError, match="Org/Model"):
        official_template("Org/Model")
