"""Offline tests for the fixed GGUF copy, checked with llama.cpp's own gguf reader."""

import hashlib
import shutil
import struct

import gguf as ggufpy  # llama.cpp's own reader, an independent check
import pytest
from conftest import gguf_string, make_gguf, write_gguf

from gguf_template_check import check as check_mod
from gguf_template_check import fix as fix_mod
from gguf_template_check.check import CheckError
from gguf_template_check.fix import fix_model, write_fixed_copy
from gguf_template_check.gguf import local_template

OLD = "{% for m in messages %}{{ m.content }}{% endfor %}"
NEW = "<s>{% for m in messages %}{{ m.content }}{% endfor %}"


def _data(path, reader):
    return b"".join(bytes(t.data.tobytes()) for t in reader.tensors)


def _official(base):
    return ([{"sha": "a" * 40, "date": "2026-01-01", "template": OLD},
             {"sha": "b" * 40, "date": "2026-01-02", "template": NEW}], "", "")


def test_fixed_copy_changes_only_the_template(tmp_path):
    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf(
        [("general.name", 8, gguf_string("tiny")), ("tokenizer.chat_template", 8, gguf_string("OLD"))],
        tensors=[("a", [4], 0, b"\x01" * 16), ("b", [2, 3], 0, b"\x02" * 24)]))
    dst = tmp_path / "m-fixed.gguf"
    res = write_fixed_copy(src, dst, "NEW template, longer than before")
    assert res == {"path": str(dst), "bytes_written": dst.stat().st_size, "named_templates": []}
    assert local_template(dst) == "NEW template, longer than before"
    old, new = ggufpy.GGUFReader(str(src)), ggufpy.GGUFReader(str(dst))
    assert [t.name for t in new.tensors] == [t.name for t in old.tensors]
    assert hashlib.sha256(_data(dst, new)).digest() == hashlib.sha256(_data(src, old)).digest()


def test_fixed_copy_adds_a_template_when_missing(tmp_path):
    src = tmp_path / "bare.gguf"
    src.write_bytes(make_gguf([("general.name", 8, gguf_string("tiny"))],
                              tensors=[("a", [4], 0, b"\x01" * 16)]))
    dst = tmp_path / "bare-fixed.gguf"
    write_fixed_copy(src, dst, "NEW template")
    assert local_template(dst) == "NEW template"
    old, new = ggufpy.GGUFReader(str(src)), ggufpy.GGUFReader(str(dst))
    assert [t.name for t in new.tensors] == [t.name for t in old.tensors]
    assert hashlib.sha256(_data(dst, new)).digest() == hashlib.sha256(_data(src, old)).digest()


def test_fixed_copy_keeps_a_custom_alignment(tmp_path):
    src = tmp_path / "m64.gguf"
    src.write_bytes(make_gguf(
        [("general.alignment", 4, struct.pack("<I", 64)),
         ("tokenizer.chat_template", 8, gguf_string("OLD"))],
        tensors=[("a", [4], 0, b"\x01" * 16)], alignment=64))
    dst = tmp_path / "m64-fixed.gguf"
    write_fixed_copy(src, dst, "NEW template")
    assert local_template(dst) == "NEW template"
    old, new = ggufpy.GGUFReader(str(src)), ggufpy.GGUFReader(str(dst))
    assert hashlib.sha256(_data(dst, new)).digest() == hashlib.sha256(_data(src, old)).digest()


def test_fixed_copy_refuses_split_names(tmp_path):
    src = tmp_path / "Model-00001-of-00003.gguf"
    src.write_bytes(make_gguf([("general.name", 8, gguf_string("tiny"))]))
    with pytest.raises(CheckError, match="shard"):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")


def test_fixed_copy_refuses_an_existing_output(tmp_path):
    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf([("general.name", 8, gguf_string("tiny"))]))
    dst = tmp_path / "out.gguf"
    dst.write_bytes(b"old copy")
    with pytest.raises(CheckError, match="already exists"):
        write_fixed_copy(src, dst, "NEW")


def test_fixed_copy_refuses_the_source_as_output(tmp_path):
    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf([("general.name", 8, gguf_string("tiny"))]))
    with pytest.raises(CheckError, match="different file"):
        write_fixed_copy(src, src, "NEW")


def test_fixed_copy_refuses_other_gguf_versions(tmp_path):
    src = tmp_path / "v1.gguf"
    src.write_bytes(b"GGUF" + struct.pack("<I", 1) + b"\0" * 64)
    with pytest.raises(CheckError, match="version 1"):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")


def test_fixed_copy_refuses_a_file_that_is_not_gguf(tmp_path):
    src = tmp_path / "m.gguf"
    src.write_bytes(b"not a gguf file at all")
    with pytest.raises(CheckError, match="not a GGUF"):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")


def test_fixed_copy_refuses_without_free_space(tmp_path, monkeypatch):
    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf([("general.name", 8, gguf_string("tiny"))],
                              tensors=[("a", [4], 0, b"\x01" * 16)]))
    real = shutil.disk_usage
    monkeypatch.setattr(fix_mod.shutil, "disk_usage", lambda p: real(p)._replace(free=0))
    with pytest.raises(CheckError, match="free space"):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")
    assert not (tmp_path / "out.gguf").exists()
    assert not (tmp_path / "out.gguf.part").exists()


def test_fix_model_writes_a_fixed_copy_next_to_the_source(tmp_path, monkeypatch):
    src = write_gguf(tmp_path / "model.gguf", template=OLD,
                     base="https://huggingface.co/Test/Base-Model")
    monkeypatch.setattr(check_mod, "_official", _official)
    res = fix_model(str(src))
    out = tmp_path / "model-fixed.gguf"
    assert res["source"] == str(src)
    assert res["output"] == str(out)
    assert res["base_model"] == "Test/Base-Model"
    assert res["official_from"] == "2026-01-02"
    assert res["verdict_after"] == "up_to_date"
    assert local_template(out) == NEW


def test_named_templates_are_reported_not_changed(tmp_path, monkeypatch):
    from gguf_template_check import check, fix

    src = tmp_path / "named.gguf"
    src.write_bytes(make_gguf(
        [("tokenizer.chat_template", 8, gguf_string("OLD")),
         ("tokenizer.chat_template.tool_use", 8, gguf_string("OLD TOOLS"))],
        tensors=[("a", [4], 0, b"\x01" * 16)]))
    monkeypatch.setattr(check, "_official",
                        lambda base: ([{"sha": "f" * 40, "date": "2026-01-02", "template": "NEW"}], "", ""))
    res = fix.fix_model(str(src), base="x/y")
    assert res["notes"] and "tokenizer.chat_template.tool_use" in res["notes"][0]
    from gguf_template_check.gguf import read_metadata
    meta = read_metadata(res["output"])
    assert meta["tokenizer.chat_template"] == "NEW" and meta["tokenizer.chat_template.tool_use"] == "OLD TOOLS"


def test_fix_refuses_a_file_that_is_already_up_to_date(tmp_path, monkeypatch):
    from gguf_template_check import check

    src = tmp_path / "current.gguf"
    src.write_bytes(make_gguf([("tokenizer.chat_template", 8, gguf_string("NEW"))],
                              tensors=[("a", [4], 0, b"\x01" * 16)]))
    monkeypatch.setattr(check, "_official",
                        lambda base: ([{"sha": "f" * 40, "date": "2026-01-02", "template": "NEW"}], "", ""))
    with pytest.raises(CheckError, match="nothing to fix"):
        fix_model(str(src), base="x/y")
    assert not (tmp_path / "current-fixed.gguf").exists()


def test_fix_keeps_a_template_that_works_better_unless_forced(tmp_path, monkeypatch):
    from gguf_template_check import check

    official = ("{% for m in messages %}{% if m.content is none %}{{ raise_exception('null') }}"
                "{% endif %}{{ m.content }}{% endfor %}")
    mine = "{% for m in messages %}{{ m.content or '' }}{% endfor %}"
    src = tmp_path / "patched.gguf"
    src.write_bytes(make_gguf([("tokenizer.chat_template", 8, gguf_string(mine))],
                              tensors=[("a", [4], 0, b"\x01" * 16)]))
    monkeypatch.setattr(check, "_official",
                        lambda base: ([{"sha": "e" * 40, "date": "2026-01-02", "template": official}], "", ""))
    with pytest.raises(CheckError, match="uploader probably fixed bugs"):
        fix_model(str(src), base="x/y")
    res = fix_model(str(src), base="x/y", force=True)
    assert res["verdict_before"] == "edited" and res["verdict_after"] == "up_to_date"


def test_fix_checks_the_output_before_any_network_work(tmp_path, monkeypatch):
    from gguf_template_check import check

    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf([("tokenizer.chat_template", 8, gguf_string("OLD"))]))
    (tmp_path / "m-fixed.gguf").write_bytes(b"x")
    monkeypatch.setattr(check, "_official", lambda base: pytest.fail("no Hub call expected"))
    with pytest.raises(CheckError, match="already exists"):
        fix_model(str(src), base="x/y")


def test_a_damaged_alignment_is_refused(tmp_path):
    src = tmp_path / "bad.gguf"
    src.write_bytes(make_gguf([("general.alignment", 4, struct.pack("<I", 0)),
                               ("tokenizer.chat_template", 8, gguf_string("OLD"))]))
    with pytest.raises(CheckError, match="general.alignment"):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")


def test_an_interrupted_copy_leaves_no_part_file(tmp_path, monkeypatch):
    from gguf_template_check import fix

    src = tmp_path / "m.gguf"
    src.write_bytes(make_gguf([("tokenizer.chat_template", 8, gguf_string("OLD"))],
                              tensors=[("a", [4], 0, b"\x01" * 16)]))
    monkeypatch.setattr(fix, "CHUNK_BYTES", 1)

    real_open = open

    def interrupting_open(path, mode="r", *a, **k):
        handle = real_open(path, mode, *a, **k)
        if "w" in mode:
            handle.write = lambda data: (_ for _ in ()).throw(KeyboardInterrupt())
        return handle

    monkeypatch.setattr("builtins.open", interrupting_open)
    with pytest.raises(KeyboardInterrupt):
        write_fixed_copy(src, tmp_path / "out.gguf", "NEW")
    monkeypatch.undo()
    assert not list(tmp_path.glob("*.part"))
