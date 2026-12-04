"""Small, polite Hugging Face Hub client. The disk cache is opt-in: set CACHE_DIR first."""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

CACHE_DIR = None
SHA = re.compile(r"[0-9a-f]{40}")
UA = "gguf-template-check/{} (https://github.com/vanshaj1999/gguf-template-check)"
# One check makes a few dozen calls; the study scripts raise this for thousands
MIN_GAP_S = 0.2
_last = [0.0]


def _get(url: str) -> tuple[int, bytes, dict]:
    wait = MIN_GAP_S - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    from . import __version__

    headers = {"User-Agent": UA.format(__version__)}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(5):
        _last[0] = time.time()
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(30 * (attempt + 1))
                continue
            return e.code, b"", dict(e.headers or {})
        except (urllib.error.URLError, TimeoutError):
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"gave up on {url}")


def _links(headers: dict) -> dict:
    return {k: v for k, v in headers.items() if k.lower() == "link"}


def _cached(url: str) -> tuple[int, bytes, dict]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    key = CACHE_DIR / hashlib.sha256(url.encode()).hexdigest()
    if key.exists():
        meta = json.loads(key.with_suffix(".json").read_text())
        return meta["status"], key.read_bytes(), meta["headers"]
    status, body, headers = _get(url)
    key.write_bytes(body)
    keep = _links(headers)
    key.with_suffix(".json").write_text(json.dumps({"url": url, "status": status, "headers": keep}))
    return status, body, keep


def fetch(url: str, cache: bool = True) -> tuple[int, bytes, dict]:
    if cache and CACHE_DIR is not None:
        return _cached(url)
    status, body, headers = _get(url)
    return status, body, _links(headers)


def fetch_json(url: str, cache: bool = True):
    status, body, headers = fetch(url, cache)
    if status != 200:
        return None, headers
    return json.loads(body), headers


def repo_info(repo: str) -> tuple[int, dict]:
    """HTTP status and model info (file list, gated flag) for one repo. Never cached."""
    status, body, _ = fetch(f"https://huggingface.co/api/models/{repo}", cache=False)
    return status, (json.loads(body) if status == 200 and body else {})


def list_quantized_gguf(base: str) -> list[dict]:
    q = urllib.parse.urlencode(
        [("filter", f"base_model:quantized:{base}"), ("filter", "gguf"), ("limit", "1000"),
         ("sort", "downloads"), ("direction", "-1"), ("expand[]", "gguf"),
         ("expand[]", "downloads"), ("expand[]", "createdAt"), ("expand[]", "lastModified")]
    )
    url = f"https://huggingface.co/api/models?{q}"
    out = []
    while url:
        page, headers = fetch_json(url)
        out.extend(page or [])
        url = None
        link = headers.get("Link") or headers.get("link") or ""
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    return out


def commits(repo: str, cache: bool = True) -> list[dict]:
    out, seen = [], set()
    for p in range(50):
        page, _ = fetch_json(f"https://huggingface.co/api/models/{repo}/commits/main?p={p}", cache)
        if not page or page[0]["id"] in seen:
            break
        seen.update(c["id"] for c in page)
        out.extend(page)
    return out


def user_cache() -> Path:
    if os.environ.get("GGUF_TEMPLATE_CHECK_CACHE"):
        return Path(os.environ["GGUF_TEMPLATE_CHECK_CACHE"])
    root = os.environ.get("XDG_CACHE_HOME") or (os.environ.get("LOCALAPPDATA") if os.name == "nt" else None)
    return Path(root or Path.home() / ".cache") / "gguf-template-check"


def _pinned_raw(url: str) -> str | None:
    # A file at a commit sha never changes, so it is safe to keep it across runs
    key = user_cache() / hashlib.sha256(url.encode()).hexdigest()
    missing = key.with_suffix(".missing")
    try:
        if key.exists():
            return key.read_text(encoding="utf-8")
        if missing.exists():
            return None
    except OSError:
        pass
    status, body, _ = _get(url)
    text = body.decode("utf-8", "replace") if status == 200 else None
    if status in (200, 404):
        try:
            key.parent.mkdir(parents=True, exist_ok=True)
            if text is None:
                missing.touch()
            else:
                key.write_text(text, encoding="utf-8")
        except OSError:
            pass
    return text


def raw_file(repo: str, rev: str, path: str, cache: bool = True) -> str | None:
    url = f"https://huggingface.co/{repo}/raw/{rev}/{path}"
    if CACHE_DIR is None and SHA.fullmatch(rev):
        return _pinned_raw(url)
    status, body, _ = fetch(url, cache)
    return body.decode("utf-8", "replace") if status == 200 else None
