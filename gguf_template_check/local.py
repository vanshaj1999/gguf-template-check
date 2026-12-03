"""Local GGUF files: where they live, and which Hub repo and base model each came from."""

import json
import os
import re
import urllib.parse
from pathlib import Path

from .gguf import NeedMore, read_metadata
from .hub import fetch_json

SHARD = re.compile(r"-\d{5}-of-")
REPO_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
HF_URL = re.compile(r"https?://huggingface\.co/([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)")


def default_dirs() -> list[Path]:
    """Every well-known model directory that exists on this machine."""
    env = os.environ.get
    home = Path.home()
    raw = [
        str(home / ".lmstudio" / "models"),
        str(home / ".cache" / "lm-studio" / "models"),
        env("LLAMA_CACHE"),
        str(home / "Library" / "Caches" / "llama.cpp"),
        str(home / ".cache" / "llama.cpp"),
        str(Path(env("LOCALAPPDATA")) / "llama.cpp") if env("LOCALAPPDATA") else None,
        env("HF_HUB_CACHE"),
        str(Path(env("HF_HOME")) / "hub") if env("HF_HOME") else None,
        str(home / ".cache" / "huggingface" / "hub"),
    ]
    out, seen = [], set()
    for item in raw:
        if not item:
            continue
        d = Path(item).expanduser()
        if d.is_dir() and str(d) not in seen:
            seen.add(str(d))
            out.append(d)
    return out


def _repo_id(value) -> str | None:
    """A Hub repo id from a URL like https://huggingface.co/org/name, or a bare org/name."""
    if not isinstance(value, str):
        return None
    text = value.strip().rstrip("/")
    m = HF_URL.fullmatch(text)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    if REPO_ID.fullmatch(text):
        return text
    return None


def _manifest(path: Path) -> dict:
    for cand in (path.parent / "manifest.json", path.with_name(path.name + ".json")):
        if not cand.is_file():
            continue
        try:
            data = json.loads(cand.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return {}


def _base_from_manifest(path: Path) -> str | None:
    for key in ("base_model", "base_model_repo"):
        repo = _repo_id(_manifest(path).get(key))
        if repo:
            return repo
    return None


def _repo_from_path(path: Path) -> str | None:
    for key in ("repo", "repo_url", "url"):
        repo = _repo_id(_manifest(path).get(key))
        if repo:
            return repo
    parts = path.resolve().parts
    for part in parts:
        if part.startswith("models--") and "--" in part[8:]:
            org, _, name = part[8:].partition("--")
            if org and name:
                return f"{org}/{name}"
    parent = path.parent
    if parent.parent.parent.name == "models":
        return f"{parent.parent.name}/{parent.name}"
    return None


def _base_from_metadata(metadata: dict) -> str | None:
    for key in ("general.source.repo_url", "general.source.url", "general.source.huggingface.repository",
                "general.base_model.0.repo_url", "general.base_model.repo_url"):
        repo = _repo_id(metadata.get(key))
        if repo:
            return repo
    return None


def _hub_bases(repo: str) -> list[str]:
    """The base models the Hub lists for one repo, or [] when it has none."""
    query = urllib.parse.urlencode([("expand[]", "baseModels")])
    info, _ = fetch_json(f"https://huggingface.co/api/models/{repo}?{query}", cache=False)
    if not info:
        return []
    return [m["id"] for m in (info.get("baseModels") or {}).get("models", [])]


def detect_base(path, metadata, online: bool = True) -> tuple[str | None, str | None]:
    """(hub_repo, base_model) for one local file. First match wins.

    With online=False it never calls the Hub, so find_local_models stays fast.
    """
    path = Path(path)
    hub_repo = _repo_from_path(path)
    # Match the repo check; general.base_model can name a parent "-Base" repo instead
    if online and hub_repo:
        bases = _hub_bases(hub_repo)
        if bases:
            return hub_repo, bases[0]
    return hub_repo, _base_from_manifest(path) or _base_from_metadata(metadata)


def find_local_models(directory=None, max_files: int = 200) -> dict:
    """GGUF files under one directory, or under the well-known model directories."""
    dirs = [Path(directory).expanduser()] if directory else default_dirs()
    searched = [str(d) for d in dirs if d.is_dir()]
    models, skipped = [], {"shard": 0, "mmproj": 0, "unreadable": 0, "beyond_max_files": 0}
    seen = set()
    for d in dirs:
        if not d.is_dir():
            continue
        for root, dirnames, filenames in os.walk(d, followlinks=False):
            dirnames.sort()
            for name in sorted(filenames):
                if not name.endswith(".gguf"):
                    continue
                if name.startswith("mmproj"):
                    skipped["mmproj"] += 1
                    continue
                if SHARD.search(name) and "-00001-of-" not in name:
                    skipped["shard"] += 1
                    continue
                path = Path(root) / name
                real = str(path.resolve())
                if real in seen:
                    continue
                seen.add(real)
                if len(models) >= max_files:
                    skipped["beyond_max_files"] += 1
                    continue
                try:
                    metadata = read_metadata(path)
                    template = metadata.get("tokenizer.chat_template")
                    hub_repo, base = detect_base(path, metadata, online=False)
                except (OSError, ValueError, NeedMore):
                    skipped["unreadable"] += 1
                    continue
                models.append({"path": str(path),
                               "size_gb": round(path.stat().st_size / 2**30, 2),
                               "hub_repo": hub_repo, "base_model": base,
                               "has_template": template is not None})
    return {"searched": searched, "models": models, "skipped": skipped}
