"""Check a running llama-server: the template it reports and the prompts it builds."""

import json
import shlex
import urllib.error
import urllib.request
from pathlib import Path

from . import local
from .check import LABELS, TOOL_CHATS, CheckError, _build_result, _versions_with_renders, compare, fix_command, is_error
from .gguf import NeedMore, read_metadata
from .render import CHECK_SCENARIOS

TIMEOUT_S = 10
EXPECTED_ENGINE_DIFFS = {"string_args_call", "reasoning_field"}
NOT_A_FAULT = ("same", "whitespace only", "works (official one fails)", "official template fails here too")


def to_openai(sc: dict) -> dict:
    msgs = []
    for m in sc["messages"]:
        m = dict(m)
        if "tool_calls" in m:
            m["tool_calls"] = [{**c, "function": {**c["function"], "arguments": (
                c["function"]["arguments"] if isinstance(c["function"]["arguments"], str)
                else json.dumps(c["function"]["arguments"]))}} for c in m["tool_calls"]]
        msgs.append(m)
    body = {"messages": msgs}
    if "tools" in sc:
        body["tools"] = sc["tools"]
    if "enable_thinking" in sc:
        body["chat_template_kwargs"] = {"enable_thinking": sc["enable_thinking"]}
    return body


def _short_error(data: dict) -> str:
    message = data.get("error") or {}
    text = message.get("message") if isinstance(message, dict) else str(message)
    text = text or json.dumps(data)
    return " ".join(text.split())[:80]


def _get_props(url: str) -> dict:
    try:
        with urllib.request.urlopen(f"{url}/props", timeout=TIMEOUT_S) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise CheckError(f"The server at {url} answered {e.code} on /props. "
                         "Pass the URL of a llama-server.") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CheckError(f"Could not reach a llama-server at {url}. Start one, for example: "
                         "llama-server -m model.gguf --jinja --host 127.0.0.1 --port 8080") from e


def _apply(url: str, body: dict) -> tuple[int, dict]:
    req = urllib.request.Request(f"{url}/apply-template", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
            return 200, json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            data = json.loads(e.read() or b"{}")
        except ValueError:
            data = {}
        return e.code, data
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CheckError(f"Could not reach a llama-server at {url}: {e}") from e


def _engine_conversations(url: str, base: str) -> tuple[list[dict], list[str]]:
    versions, _, _ = _versions_with_renders(base)
    ref = versions[-1]["renders"]
    rows, problems = [], []
    for name, sc in CHECK_SCENARIOS.items():
        status, data = _apply(url, to_openai(sc))
        if status == 200 and isinstance(data.get("prompt"), str):
            state = compare(data["prompt"], ref[name], name)
            if state == "different prompt" and name in EXPECTED_ENGINE_DIFFS:
                state = "different (llama.cpp rewrites this input, expected)"
        elif is_error(ref[name]):
            state = "official template fails here too"
        else:
            state = f"server error: {_short_error(data)}"
        rows.append({"name": name, "label": LABELS[name], "status": state})
        if state == "TOOLS DROPPED":
            problems.append("llama-server drops the tool definitions from the prompt, "
                            "so the model can't call your tools.")
        elif state.startswith("server error") and name in TOOL_CHATS:
            problems.append(f"llama-server could not build the '{LABELS[name]}' prompt. "
                            "Add --jinja when you start it, so it applies the template to tool calls.")
    return rows, problems


def check_server(url: str = "http://127.0.0.1:8080", base: str | None = None) -> dict:
    """Check a running llama-server: its template text and its built prompts."""
    url = url.rstrip("/")
    props = _get_props(url)
    template = props.get("chat_template")
    model_path = props.get("model_path") or ""
    build = props.get("build_info") or ""
    bos = props.get("bos_token") or ""
    eos = props.get("eos_token") or ""
    base_from = "argument" if base else "detected from the server's model file"
    if not base and model_path:
        p = Path(model_path)
        if p.is_file():
            try:
                _, base = local.detect_base(p, read_metadata(p))
            except (OSError, ValueError, NeedMore):
                base = None
    if not base:
        raise CheckError("The server's model has no base model we could find. Pass --base, "
                         "e.g. --base Qwen/Qwen3-0.6B.")
    if not template:
        raise CheckError("The server reports no chat template. Start llama-server with --jinja, "
                         "so it uses the template inside the file.")
    result = _build_result(model_path or url, base, template, bos, eos, base_from)
    rows, problems = _engine_conversations(url, base)
    off = [r for r in rows if not (r["status"] in NOT_A_FAULT
                                   or r["status"].startswith("different (llama.cpp"))]
    # The file-level hint says "check llama-server", which this function just did
    file_notes = [p for p in result["problems"] if not p.startswith("llama.cpp has its own")]
    if off:
        summary = f"llama-server builds a different prompt for {len(off)} of {len(rows)} test chats."
        result["fix"] = [fix_command(f"--server {shlex.quote(url)}", base, base_from),
                         "Restart llama-server with --jinja --chat-template-file chat_template.jinja"]
    else:
        summary = f"llama-server builds the current official prompt for all {len(rows)} test chats, " \
                  "so this server needs no fix."
        result["fix"] = []
        if file_notes:
            file_notes = ["The template inside the file is older, so apps that read it directly may "
                          "still break: " + " ".join(file_notes)]
    result["problems"] = list(dict.fromkeys(problems + file_notes))
    result["server_ok"] = not off
    result["server_summary"] = summary
    result["server"] = {"url": url, "model_path": model_path, "build": build}
    result["engine_conversations"] = rows
    return result
