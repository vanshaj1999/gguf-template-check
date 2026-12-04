"""Core checks: a GGUF template against every official version of its base model."""

import difflib
import os
import shlex
import time
import urllib.parse
from pathlib import Path

from . import local
from .diagnose import diagnose
from .gguf import local_template, read_metadata
from .hub import fetch_json, repo_info
from .render import CHECK_SCENARIOS, TOOL_CHATS, render_all, squash
from .templates import PY_ENCODER, classify, official_versions

LABELS = {
    "plain": "plain question",
    "system": "system prompt",
    "multi_turn": "multi-turn chat",
    "tools": "tool definitions",
    "system_tools": "system prompt and tools",
    "tool_result": "tool call and its result",
    "thinking_off": "thinking switched off",
    "history_thinking": "earlier reasoning in the chat",
    "reasoning_field": "reasoning_content field",
    "null_content_call": "tool call with null content",
    "string_args_call": "tool call, arguments as a string",
    "parallel_calls": "two tool calls at once",
    "nested_tool_params": "nested tool parameters",
    "multi_turn_tools": "tool call in an earlier turn",
    "empty_tool_result": "empty tool result",
    "unicode_text": "non-English text",
    "call_without_content_key": "tool call with no content key",
}
OFFICIAL_CACHE_S = 3600.0
# check_template.py swaps this so fix commands match how the user ran the tool
PROG = "gguf-template-check"
_official_cache: dict = {}


class CheckError(Exception):
    """An expected failure. The message tells the user what to do next."""


def is_error(text: str) -> bool:
    return text.startswith(("ERROR", "PARSE_ERROR"))


def compare(mine: str, ref: str, chat: str = "") -> str:
    if mine == ref or (is_error(mine) and is_error(ref)):
        return "same"
    if is_error(mine):
        return "FAILS: " + mine.split(":", 1)[-1].strip()[:60]
    if is_error(ref):
        return "works (official one fails)"
    if chat in TOOL_CHATS:
        names = [t["function"]["name"] for t in CHECK_SCENARIOS.get(chat, {}).get("tools", [])]
        if any(n in ref and n not in mine for n in names):
            return "TOOLS DROPPED"
    if squash(mine) == squash(ref):
        return "whitespace only"
    return "different prompt"


def _hub_template(repo: str) -> tuple[str | None, str, str, list[str]]:
    query = urllib.parse.urlencode([("expand[]", "gguf"), ("expand[]", "baseModels")])
    info, _ = fetch_json(f"https://huggingface.co/api/models/{repo}?{query}", cache=False)
    if info is None:
        raise CheckError(f"Could not find {repo} on Hugging Face. Check the id, or set HF_TOKEN for a "
                         "private or gated repo.")
    gguf = info.get("gguf") or {}
    bases = [m["id"] for m in (info.get("baseModels") or {}).get("models", [])]
    return gguf.get("chat_template"), gguf.get("bos_token") or "", gguf.get("eos_token") or "", bases


def _official(base: str) -> tuple[list[dict], str, str]:
    entry = _official_cache.get(base)
    if entry and entry[0] > time.time():
        return entry[1], entry[2], entry[3]
    try:
        versions, bos, eos = official_versions(base, cache=False)
    except RuntimeError as e:
        raise CheckError(f"The Hugging Face Hub did not answer ({e}). Try again in a few minutes.") from None
    if versions:
        _official_cache[base] = (time.time() + OFFICIAL_CACHE_S, versions, bos, eos)
    return versions, bos, eos


def no_template_reason(base: str) -> str:
    """Why no official template could be read, and what to do about it."""
    try:
        status, info = repo_info(base)
    except RuntimeError as e:
        return f"The Hugging Face Hub did not answer ({e}). Try again in a few minutes."
    token = bool(os.environ.get("HF_TOKEN"))
    page = f"https://huggingface.co/{base}"
    if status != 200:
        return f"Could not find {base} on Hugging Face. Check the id" + ("." if token else
                                                                         ", or set HF_TOKEN for a private repo.")
    if info.get("gated"):
        if token:
            return f"{base} is gated and your HF_TOKEN can't read its files. Accept its terms at {page} " \
                   "with the same account."
        return f"{base} is gated. Accept its terms at {page}, then set HF_TOKEN."
    files = [f["rfilename"] for f in info.get("siblings") or []]
    reason = f"{base} has no Jinja chat template (no chat_template in tokenizer_config.json and no " \
             "chat_template.jinja)."
    code = sorted(f for f in files if PY_ENCODER.search(f))
    if code:
        reason += f" Its chat format is Python code ({code[0]}), which GGUF apps can't run."
    return reason + " If it is a pretrained base model, pass its chat (instruct) model with --base."


def _versions_with_renders(base: str) -> tuple[list[dict], str, str]:
    versions, base_bos, base_eos = _official(base)
    if not versions:
        raise CheckError(no_template_reason(base))
    for v in versions:
        if "renders" not in v:
            v["renders"] = render_all(v["template"], base_bos, base_eos, CHECK_SCENARIOS)
    return versions, base_bos, base_eos


def _load(model: str, base: str | None = None) -> tuple[str | None, str, str, str, str]:
    """Resolve a repo id or local file into (template, bos, eos, base, base_from). Raises CheckError."""
    base_from = "argument" if base else ""
    p = Path(model).expanduser()
    if p.suffix == ".gguf":
        if not p.exists():
            raise CheckError(f"No such file: {model}. Check the path, or pass a Hugging Face repo id.")
        try:
            template = local_template(p)
        except (OSError, ValueError) as e:
            raise CheckError(str(e)) from None
        bos = eos = ""
        if not base:
            try:
                metadata = read_metadata(p)
            except (OSError, ValueError) as e:
                raise CheckError(str(e)) from None
            _, base = local.detect_base(p, metadata)
            base_from = "detected from the file"
        if not base:
            raise CheckError(f"No base model found for {model}. Pass one with --base, "
                              "e.g. --base Qwen/Qwen3-8B.")
    else:
        try:
            template, bos, eos, bases = _hub_template(model)
        except RuntimeError as e:
            raise CheckError(f"The Hugging Face Hub did not answer ({e}). Try again in a few minutes.") from None
        if not base:
            base, base_from = (bases[0] if bases else None), "Hub listing"
        if not base:
            raise CheckError("No base model listed for this upload. Pass it with --base, "
                             "e.g. --base Qwen/Qwen3-8B")
    if not template:
        raise CheckError(f"{model} has no chat template inside it, so your app will fall back to its own.")
    return template, bos, eos, base, base_from


def fix_command(target: str, base: str, base_from: str) -> str:
    """The --save command for this exact check, quoted so it can be pasted into a shell."""
    flag = "" if base_from == "Hub listing" else f" --base {shlex.quote(base)}"
    return f"{PROG} {target}{flag} --save chat_template.jinja"


def _build_result(model: str, base: str, template: str, bos: str, eos: str,
                  base_from: str = "Hub listing") -> dict:
    versions, base_bos, base_eos = _versions_with_renders(base)
    current = versions[-1]
    mine = render_all(template, bos or base_bos, eos or base_eos, CHECK_SCENARIOS)
    cls, _, _ = classify(mine, current["renders"], versions[:-1])
    rows = {s: compare(mine[s], current["renders"][s], s) for s in CHECK_SCENARIOS}
    if cls == "same":
        verdict, matches = "up_to_date", None
        summary = "It builds the same prompt as the current official template."
    elif cls.startswith("stale:"):
        verdict, matches = "out_of_date", cls[6:]
        summary = f"It builds the same prompt as the official template from {matches}."
    elif cls == "whitespace":
        verdict, matches = "whitespace_only", None
        summary = "It builds the same prompt as the current official template apart from spaces " \
                  "and line breaks."
    else:
        verdict, matches = "edited", None
        summary = "It matches no official version, so someone edited it."
    problems, fix = [], []
    fails = [s for s, st in rows.items() if st.startswith("FAILS")]
    dropped = [s for s, st in rows.items() if st == "TOOLS DROPPED"]
    tool_diff = [s for s, st in rows.items() if s in TOOL_CHATS and st == "different prompt"]
    better = [s for s, st in rows.items() if st == "works (official one fails)"]
    if fails or dropped or tool_diff:
        if fails:
            problems.append("Python apps (transformers, llama-cpp-python) will raise an error on the "
                             "FAILS chats.")
        if dropped:
            problems.append("The tool definitions never reach the model, so it can't call your tools.")
        if tool_diff:
            problems.append("Tool calls get a different prompt. Test tool use before you rely on it.")
        problems.append("llama.cpp has its own template engine and patches some gaps, so check there with "
                        "llama-server's /apply-template endpoint (the --server option does it for you).")
    if better:
        problems.append(f"This file's template works on {len(better)} chat(s) where the official one fails, "
                        "so the uploader probably fixed bugs. Keep it unless a feature you need breaks.")
    if verdict in ("out_of_date", "edited") and not better:
        fix = [fix_command(shlex.quote(model), base, base_from),
               "llama-server -m model.gguf --jinja --chat-template-file chat_template.jinja"]
    return {"model": model, "base_model": base, "base_from": base_from, "verdict": verdict,
            "matches_official_from": matches, "current_official_from": current["date"],
            "official_versions": len(versions),
            "official_template_path": current.get("path", "chat_template.jinja"),
            "official_note": current.get("note", ""),
            "conversations": [{"name": s, "label": LABELS[s], "status": rows[s]} for s in CHECK_SCENARIOS],
            "problems": problems, "causes": diagnose(rows), "fix": fix, "summary": summary}


def check_model(model: str, base: str | None = None) -> dict:
    """Check one GGUF: a Hugging Face repo id or a local .gguf file path."""
    template, bos, eos, base, base_from = _load(model, base)
    return _build_result(model, base, template, bos, eos, base_from)


def official_template(base: str, save_path: str | None = None, overwrite: bool = True) -> dict:
    """The current official template of one base model, optionally written to a file."""
    versions, _, _ = _versions_with_renders(base)
    current = versions[-1]
    saved_to = None
    if save_path:
        target = Path(save_path).expanduser()
        if target.exists() and not overwrite:
            raise CheckError(f"{save_path} already exists. Pick another path, or set overwrite to true.")
        try:
            target.write_text(current["template"], encoding="utf-8")
        except OSError as e:
            raise CheckError(f"Could not write {save_path}: {e.strerror or e}") from None
        saved_to = str(target)
    return {"base_model": base, "date": current["date"], "template": current["template"],
            "path": current.get("path", "chat_template.jinja"), "note": current.get("note", ""),
            "saved_to": saved_to}


def prompt_diff(model: str, conversation: str, base: str | None = None) -> dict:
    """A unified diff of one rendered conversation: the file against the current official."""
    if conversation not in CHECK_SCENARIOS:
        raise CheckError(f"Unknown conversation '{conversation}'. Valid names: {', '.join(CHECK_SCENARIOS)}")
    template, bos, eos, base, _ = _load(model, base)
    versions, base_bos, base_eos = _versions_with_renders(base)
    current = versions[-1]
    mine = render_all(template, bos or base_bos, eos or base_eos, CHECK_SCENARIOS)
    ref = current["renders"]
    status = compare(mine[conversation], ref[conversation], conversation)
    diff = "".join(difflib.unified_diff(
        mine[conversation].splitlines(keepends=True),
        ref[conversation].splitlines(keepends=True),
        fromfile="file prompt", tofile="current official prompt"))
    return {"conversation": conversation, "label": LABELS[conversation], "status": status,
            "diff": diff[:8000]}
