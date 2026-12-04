"""Official template history from the base repo, and the verdict classification."""

import json
import re

from .hub import commits, raw_file, repo_info
from .render import squash


def _token(v):
    return v.get("content", "") if isinstance(v, dict) else (v or "")


def _template_from(tok_cfg: str | None, jinja_file: str | None) -> str | None:
    if jinja_file:
        return jinja_file
    if not tok_cfg:
        return None
    ct = json.loads(tok_cfg).get("chat_template")
    if isinstance(ct, list):
        named = {t.get("name"): t.get("template") for t in ct}
        return named.get("default") or next(iter(named.values()), None)
    return ct


ROOT = ""
PY_ENCODER = re.compile(r"(^|/)encoding_\w+\.py$")


def template_folders(files: list[str]) -> list[str]:
    """Subfolders that hold a template file, for repos that keep none in the root."""
    names = ("chat_template.jinja", "tokenizer_config.json")
    found = {f.rsplit("/", 1)[0] + "/" for f in files if f.count("/") == 1 and f.rsplit("/", 1)[1] in names}
    # Folders with a .jinja file first, then by name, so tokenizer-compat/ wins over original/
    return sorted(found, key=lambda d: (d + "chat_template.jinja" not in files, d))[:3]


def folder_note(base: str, folder: str, files: list[str]) -> str:
    note = f"{base} keeps its Jinja chat template in {folder}, not in the repo root."
    code = sorted(f for f in files if PY_ENCODER.search(f))
    if code:
        note += (f" Its main chat format is Python code ({code[0]}). The Jinja file is the maker's copy for "
                 "apps that need Jinja, such as llama.cpp, so this check compares against that copy.")
    return note


def _history(base: str, folder: str, cache: bool) -> list[dict]:
    history = sorted(commits(base, cache), key=lambda c: c["date"])
    versions, seen = [], set()
    for c in history:
        tpl = _template_from(raw_file(base, c["id"], folder + "tokenizer_config.json"),
                             raw_file(base, c["id"], folder + "chat_template.jinja"))
        if tpl and tpl not in seen:
            seen.add(tpl)
            versions.append({"sha": c["id"], "date": c["date"][:10], "template": tpl,
                             "path": folder + "chat_template.jinja"})
    return versions


def official_versions(base: str, cache: bool = True) -> tuple[list[dict], str, str]:
    """All distinct official templates in the base repo history, oldest first."""
    versions, folder = _history(base, ROOT, cache), ROOT
    if not versions:
        status, info = repo_info(base)
        files = [f["rfilename"] for f in info.get("siblings") or []] if status == 200 else []
        for folder in template_folders(files):
            versions = _history(base, folder, cache)
            if versions:
                note = folder_note(base, folder, files)
                for v in versions:
                    v["note"] = note
                break
    cfg = json.loads(raw_file(base, "main", "tokenizer_config.json", cache) or "{}")
    if versions and folder and not (cfg.get("bos_token") or cfg.get("eos_token")):
        cfg = json.loads(raw_file(base, "main", folder + "tokenizer_config.json", cache) or "{}")
    return versions, _token(cfg.get("bos_token")), _token(cfg.get("eos_token"))


def _norm(r: dict) -> dict:
    return {s: "ERROR" if v.startswith(("ERROR", "PARSE_ERROR")) else v for s, v in r.items()}


def classify(up_renders: dict, current: dict, older: list[dict]) -> tuple[str, list[str], list[str]]:
    up_renders, current = _norm(up_renders), _norm(current)
    older = [{**v, "renders": _norm(v["renders"])} for v in older]
    names = list(up_renders)
    diff = [s for s in names if up_renders[s] != current[s]]
    if not diff:
        return "same", [], []
    for v in older:
        if all(up_renders[s] == v["renders"][s] for s in names):
            return f"stale:{v['date']}", diff, []
    ws_only = [s for s in diff if squash(up_renders[s]) == squash(current[s])]
    if len(ws_only) == len(diff):
        return "whitespace", diff, ws_only
    return "differs", diff, ws_only
