"""Shared test setup: repo root import, the --network switch, a tiny GGUF writer."""

import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_addoption(parser):
    parser.addoption("--network", action="store_true",
                     help="run the tests that call the live Hugging Face Hub")


def pytest_configure(config):
    config.addinivalue_line("markers", "network: calls the live Hugging Face Hub")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--network"):
        return
    skip = pytest.mark.skip(reason="pass --network to run Hub tests")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip)


def gguf_string(s: str) -> bytes:
    raw = s.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf_array(values, fmt="i") -> bytes:
    # GGUF array layout: <I element type><Q count> then the values. Type 5 is int32.
    return struct.pack("<IQ", 5, len(values)) + struct.pack(f"<{len(values)}{fmt}", *values)


def make_gguf(kvs, tensors=None, alignment=32) -> bytes:
    """A GGUF v3 file: header, optional tensor infos, padding, then tensor data."""
    tensors = list(tensors or [])
    body = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, kind, value in kvs:
        body += gguf_string(key) + struct.pack("<I", kind) + value
    infos, data, offset = b"", b"", 0
    for name, dims, ggml_type, raw in tensors:
        pad = b"\0" * (-offset % alignment)
        data, offset = data + pad, offset + len(pad)
        infos += gguf_string(name) + struct.pack("<I", len(dims))
        infos += struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ggml_type, offset)
        data, offset = data + raw, offset + len(raw)
    header = body + infos
    return header + b"\0" * (-len(header) % alignment) + data


def write_gguf(path: Path, template: str | None = "{{ messages[0].content }}",
               base: str | None = None, array: bool = False) -> Path:
    kvs = [("general.name", 8, gguf_string("tiny"))]
    if array:
        kvs.append(("tokenizer.ggml.token_type", 9, gguf_array([1, 1, 3])))
    if base:
        kvs.append(("general.base_model.0.repo_url", 8, gguf_string(base)))
    if template is not None:
        kvs.append(("tokenizer.chat_template", 8, gguf_string(template)))
    path.write_bytes(make_gguf(kvs))
    return path


@pytest.fixture(autouse=True)
def _private_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("GGUF_TEMPLATE_CHECK_CACHE", str(tmp_path_factory.getbasetemp() / "hub-cache"))
