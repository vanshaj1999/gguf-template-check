"""Offline tests for check_server against a fake llama-server in a thread."""

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gguf_template_check import check as check_mod
from gguf_template_check.check import CheckError
from gguf_template_check.render import CHECK_SCENARIOS, render_all
from gguf_template_check.server_check import check_server, to_openai

OFFICIAL = ("{% if tools %}{{ tools | tojson }}{% endif %}{% for m in messages %}{{ m.content }}"
            "{% if m.tool_calls %}{{ m.tool_calls[0].function.arguments | tojson }}{% endif %}{% endfor %}")
RENDERS = render_all(OFFICIAL, scenarios=CHECK_SCENARIOS)
# tool_result and string_args_call send the same body, so the first name wins, like llama.cpp
BODY_TO_NAME = {}
for _name, _sc in CHECK_SCENARIOS.items():
    BODY_TO_NAME.setdefault(json.dumps(to_openai(_sc), sort_keys=True), _name)


def fake_official(base):
    return ([{"sha": "abc123", "date": "2026-01-02", "template": OFFICIAL}], "", "")


BROKEN = {"tools"}


def _response_for(name):
    if name in BROKEN:
        return "What is the weather in Adelaide right now?"
    return RENDERS[name]


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/props":
            body = json.dumps({"chat_template": OFFICIAL, "model_path": "", "model_alias": "",
                               "build_info": "b12359-test", "bos_token": "", "eos_token": ""}).encode()
            self.send_response(200)
        else:
            body = b"{}"
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        name = BODY_TO_NAME.get(json.dumps(json.loads(self.rfile.read(length)), sort_keys=True))
        if self.path != "/apply-template" or name is None:
            body = json.dumps({"error": {"message": "no such endpoint"}}).encode()
            self.send_response(400)
        else:
            body = json.dumps({"prompt": _response_for(name)}).encode()
            self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server(monkeypatch):
    monkeypatch.setattr(check_mod, "_official", fake_official)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()
    httpd.server_close()


def test_check_server_reports_tools_dropped_and_expected_diff(fake_server):
    res = check_server(fake_server, base="Test/Base-Model")
    assert res["verdict"] == "up_to_date"
    assert res["server"] == {"url": fake_server, "model_path": "", "build": "b12359-test"}
    rows = {row["name"]: row["status"] for row in res["engine_conversations"]}
    assert rows["tools"] == "TOOLS DROPPED"
    assert rows["string_args_call"] == "different (llama.cpp rewrites this input, expected)"
    assert rows["plain"] == "same"
    assert rows["parallel_calls"] == "same"
    assert any("drops the tool definitions" in p for p in res["problems"])
    assert res["server_ok"] is False
    assert res["fix"][0] == (f"gguf-template-check --server {fake_server} --base Test/Base-Model "
                             "--save chat_template.jinja")


def test_check_server_expected_diff_is_not_a_problem(fake_server):
    res = check_server(fake_server, base="Test/Base-Model")
    assert not any("string arguments" in p for p in res["problems"])


def test_check_server_with_only_expected_diffs_needs_no_fix(fake_server, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "BROKEN", set())
    res = check_server(fake_server, base="Test/Base-Model")
    assert res["server_ok"] is True
    assert res["fix"] == []
    assert res["server_summary"].endswith("so this server needs no fix.")


def test_check_server_unreachable():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    with pytest.raises(CheckError, match=f"127.0.0.1:{port}"):
        check_server(f"http://127.0.0.1:{port}", base="Test/Base-Model")
