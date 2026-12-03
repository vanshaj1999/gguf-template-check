"""Official template history from the base repo, and the verdict classification."""

import json

from .hub import commits, raw_file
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


def official_versions(base: str, cache: bool = True) -> tuple[list[dict], str, str]:
    """All distinct official templates in the base repo history, oldest first."""
    history = sorted(commits(base, cache), key=lambda c: c["date"])
    versions, seen = [], set()
    for c in history:
        tpl = _template_from(raw_file(base, c["id"], "tokenizer_config.json"),
                             raw_file(base, c["id"], "chat_template.jinja"))
        if tpl and tpl not in seen:
            seen.add(tpl)
            versions.append({"sha": c["id"], "date": c["date"][:10], "template": tpl})
    cfg = json.loads(raw_file(base, "main", "tokenizer_config.json", cache) or "{}")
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
