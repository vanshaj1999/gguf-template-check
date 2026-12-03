"""Write a fixed GGUF copy: a new header with the official template, tensor data unchanged."""

import shutil
import struct
from pathlib import Path

from . import local
from .check import CheckError, _versions_with_renders, check_model
from .gguf import MAX_HEADER, NeedMore, Reader
from .local import SHARD

TEMPLATE_KEY = "tokenizer.chat_template"
CHUNK_BYTES = 16 << 20
FREE_SLACK = 1 << 20


def _align(offset: int, alignment: int) -> int:
    return -(-offset // alignment) * alignment


def _template_pair(template: str) -> bytes:
    raw = template.encode("utf-8")
    return (struct.pack("<Q", len(TEMPLATE_KEY)) + TEMPLATE_KEY.encode()
            + struct.pack("<IQ", 8, len(raw)) + raw)


def _parse_header(path: Path) -> dict:
    """The raw bytes of every header section, plus where the tensor data starts."""
    size = 8 << 20
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(size)
            r = Reader(buf)
            try:
                if r.take(4) != b"GGUF":
                    raise CheckError(f"{path} is not a GGUF file.")
                version = r.num("<I")
                if version not in (2, 3):
                    raise CheckError(f"{path} is GGUF version {version}; only versions 2 and 3 "
                                     "can be fixed.")
                tensor_count = r.num("<Q")
                pairs, template_index, alignment, named = [], None, 32, []
                for idx in range(r.num("<Q")):
                    start = r.i
                    key = r.string()
                    kind = r.num("<I")
                    value = r.value(kind)
                    pairs.append(buf[start:r.i])
                    if key == TEMPLATE_KEY:
                        template_index = idx
                    elif key.startswith(TEMPLATE_KEY + "."):
                        named.append(key)
                    elif key == "general.alignment":
                        if not isinstance(value, int) or value <= 0 or value % 8:
                            raise CheckError(f"{path} has a damaged general.alignment value ({value}).")
                        alignment = value
                info_start = r.i
                for _ in range(tensor_count):
                    r.string()
                    n_dims = r.num("<I")
                    r.take(n_dims * 8)
                    r.take(12)
                return {"version": version, "tensor_count": tensor_count, "pairs": pairs,
                        "template_index": template_index, "alignment": alignment, "named": named,
                        "infos": buf[info_start:r.i],
                        "data_start": _align(r.i, alignment)}
            except ValueError as e:
                raise CheckError(f"{path} has a header the fixer cannot read: {e}") from None
            except NeedMore:
                if len(buf) < size:
                    raise CheckError(f"{path} ends inside its header, so it is probably "
                                     "damaged.") from None
                if size >= MAX_HEADER:
                    raise CheckError(f"{path} has a header over {MAX_HEADER >> 20} MB, so it is "
                                     "probably damaged.") from None
                size *= 2


def write_fixed_copy(src: Path, dst: Path, template: str) -> dict:
    """Copy one GGUF with a new chat template in its header. Tensor data is streamed unchanged."""
    src, dst = Path(src), Path(dst)
    if SHARD.search(src.name):
        raise CheckError(f"{src.name} is one shard of a split model, so a fixed copy would be "
                         "incomplete. Fix the complete file instead.")
    if not src.is_file():
        raise CheckError(f"No such file: {src}. Check the path, or pass a Hugging Face repo id.")
    if src.resolve() == dst.resolve():
        raise CheckError("The output must be a different file from the source.")
    if dst.exists():
        raise CheckError(f"{dst} already exists. Pick another output path.")
    try:
        head = _parse_header(src)
    except OSError as e:
        raise CheckError(f"Could not read {src}: {e.strerror or e}") from None
    if head["template_index"] is None:
        head["pairs"].append(_template_pair(template))
    else:
        head["pairs"][head["template_index"]] = _template_pair(template)
    core = (b"GGUF" + struct.pack("<IQQ", head["version"], head["tensor_count"], len(head["pairs"]))
            + b"".join(head["pairs"]) + head["infos"])
    pad = b"\0" * (-len(core) % head["alignment"])
    data_bytes = src.stat().st_size - head["data_start"]
    needed = len(core) + len(pad) + data_bytes + FREE_SLACK
    try:
        free = shutil.disk_usage(dst.parent or Path(".")).free
    except OSError as e:
        raise CheckError(f"Could not check the output folder {dst.parent}: {e.strerror or e}") from None
    if free < needed:
        raise CheckError(f"Not enough free space for the fixed copy (about {needed >> 20} MB "
                         f"needed on {dst.parent}). Free some space or pick another output path.")
    part = dst.with_name(dst.name + ".part")
    try:
        with open(part, "wb") as out, open(src, "rb") as f:
            out.write(core + pad)
            f.seek(head["data_start"])
            while chunk := f.read(CHUNK_BYTES):
                out.write(chunk)
        if dst.exists():
            raise CheckError(f"{dst} appeared while the copy was written. Nothing was replaced.")
        part.rename(dst)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise CheckError(f"Could not write {dst}: {e.strerror or e}") from None
    except BaseException:
        # A Ctrl-C mid-copy must not leave a multi-GB .part file behind
        part.unlink(missing_ok=True)
        raise
    return {"path": str(dst), "bytes_written": len(core) + len(pad) + data_bytes,
            "named_templates": head["named"]}


def fix_model(path: str, output: str | None = None, base: str | None = None, force: bool = False) -> dict:
    """Write a copy of a local GGUF with the current official template inside it, then check it."""
    from .gguf import read_metadata

    src = Path(path).expanduser()
    if src.suffix != ".gguf":
        raise CheckError(f"--fix works on a local .gguf file, not on {path}. Check a Hugging Face "
                         "repo id instead and save its template with --save.")
    if not src.is_file():
        raise CheckError(f"No such file: {src}. Check the path, or pass a Hugging Face repo id.")
    dst = Path(output).expanduser() if output else src.with_name(f"{src.stem}-fixed.gguf")
    if SHARD.search(src.name):
        raise CheckError(f"{src.name} is one shard of a split model, so a fixed copy would be "
                         "incomplete. Fix the complete file instead.")
    if dst.exists():
        raise CheckError(f"{dst} already exists. Pick another output path.")
    if not base:
        try:
            metadata = read_metadata(src)
        except (OSError, ValueError) as e:
            raise CheckError(str(e)) from None
        _, base = local.detect_base(src, metadata)
    if not base:
        raise CheckError(f"No base model found for {src}. Pass one with --base, "
                         "e.g. --base Qwen/Qwen3-8B.")
    before = check_model(str(src), base)
    if before["verdict"] == "up_to_date":
        raise CheckError(f"{src.name} already has the current official template, so there is nothing to fix.")
    better = [c["label"] for c in before["conversations"] if c["status"] == "works (official one fails)"]
    if better and not force:
        raise CheckError(f"The template in {src.name} works where the official one fails ({', '.join(better)}), "
                         "so the uploader probably fixed bugs. Keep the file, or force the fix if you are sure.")
    versions, _, _ = _versions_with_renders(base)
    current = versions[-1]
    written = write_fixed_copy(src, dst, current["template"])
    after = check_model(str(dst), base)
    notes = []
    if written["named_templates"]:
        # llama.cpp can use a named template such as tool_use for tool calls
        notes.append("Only the default template was replaced. This file also carries "
                     f"{', '.join(written['named_templates'])}, which still hold the uploader's version.")
    return {"source": str(src), "output": str(dst), "base_model": base, "verdict_before": before["verdict"],
            "official_from": current["date"], "verdict_after": after["verdict"], "notes": notes}
