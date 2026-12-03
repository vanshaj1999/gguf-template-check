"""Tests that call the live Hugging Face Hub. Run with: pytest -q --network."""

import os

import pytest

from gguf_template_check.check import CheckError, check_model

pytestmark = pytest.mark.network


def test_qwen3_8b_gguf_is_out_of_date():
    res = check_model("Qwen/Qwen3-8B-GGUF")
    assert res["verdict"] == "out_of_date"
    assert res["matches_official_from"] == "2025-04-28"
    assert res["base_model"] == "Qwen/Qwen3-8B"
    assert res["official_versions"] >= 2


@pytest.mark.parametrize("repo, verdict, since, broken, has_fix", [
    ("lmstudio-community/Mistral-7B-Instruct-v0.3-GGUF", "out_of_date", "2024-05-22",
     {"system": "FAILS", "tools": "TOOLS DROPPED"}, True),
    ("Qwen/Qwen2.5-7B-Instruct-GGUF", "out_of_date", "2024-09-18", {"tools": "different prompt"}, True),
    ("unsloth/gpt-oss-20b-GGUF", "edited", None, {"null_content_call": "works (official one fails)"}, False),
    ("unsloth/Phi-4-mini-instruct-GGUF", "up_to_date", None, {}, False),
])
def test_study_families_keep_their_verdicts(repo, verdict, since, broken, has_fix):
    res = check_model(repo)
    assert (res["verdict"], res["matches_official_from"]) == (verdict, since)
    rows = {c["name"]: c["status"] for c in res["conversations"]}
    for name, status in broken.items():
        assert rows[name].startswith(status)
    assert bool(res["fix"]) == has_fix


@pytest.mark.skipif(bool(os.environ.get("HF_TOKEN")), reason="a token can open the gated repo")
def test_gated_base_without_token_says_what_to_do():
    with pytest.raises(CheckError, match="HF_TOKEN"):
        check_model("bartowski/Meta-Llama-3.1-8B-Instruct-GGUF")


def test_missing_repo_is_a_check_error():
    with pytest.raises(CheckError, match="Could not find"):
        check_model("nobody/missing-GGUF")
