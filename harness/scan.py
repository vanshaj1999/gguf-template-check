# /// script
# requires-python = ">=3.11"
# dependencies = ["jinja2>=3.1"]
# ///
"""Test A: compare the chat template inside every GGUF upload with the official one."""

import csv
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gguf_template_check import hub
from gguf_template_check.render import SCENARIOS, render_all
from gguf_template_check.templates import classify, official_versions

hub.CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "cache"
hub.MIN_GAP_S = 0.8

FAMILIES = [
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen2.5-7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "microsoft/Phi-4-mini-instruct",
    "openai/gpt-oss-20b",
]
QUANT_WORDS = re.compile(
    r"gguf|imatrix|i1|i-?quants?|quant(ized|s)?|[iq]?q\d(_[a-z0-9]+)*|iq\d\w*|bf16|fp16|f16|f32|"
    r"[0-9.]+bits?|bits?|ud|static|weighted|llamacpp|llama\.cpp|ollama|lmstudio|gsq|rco|autoround|"
    r"awq|gptq|mxfp4|nvfp4|fp8|int[48]|w[48]a\d+", re.IGNORECASE)
OUT = Path(__file__).resolve().parent.parent / "results"


def pure_repack(repo: str, base: str) -> bool:
    """True when the repo name is only the base model name plus quantisation words."""
    name = repo.split("/")[1].lower()
    variants = {base.split("/")[1].lower(), base.lower().replace("/", "_"),
                base.lower().replace("/", "-")}
    for variant in sorted(variants, key=len, reverse=True):
        name = name.replace(variant, " ")
        name = name.replace(variant.replace("-", "_"), " ").replace(variant.replace(".", "_"), " ")
    tokens = [t.strip("_.") for t in re.split(r"[-\s]+", name) if t.strip("_.")]
    return all(QUANT_WORDS.fullmatch(t) for t in tokens)


def scan_family(base: str, writer) -> None:
    versions, bos, eos = official_versions(base)
    fam_dir = OUT / "official" / base.replace("/", "__")
    fam_dir.mkdir(parents=True, exist_ok=True)
    for i, v in enumerate(versions):
        (fam_dir / f"v{i}_{v['date']}.jinja").write_text(v["template"])
        v["renders"] = render_all(v["template"], bos, eos)
    current, older = versions[-1]["renders"], versions[:-1]
    uploads = hub.list_quantized_gguf(base)
    print(f"{base}: {len(versions)} official versions, {len(uploads)} uploads", file=sys.stderr)
    for m in uploads:
        g = m.get("gguf") or {}
        tpl = g.get("chat_template") or ""
        row = {"family": base, "repo": m["id"], "author": m["id"].split("/")[0],
               "official": m["id"].split("/")[0] == base.split("/")[0],
               "pure_repack": pure_repack(m["id"], base),
               "downloads": m.get("downloads", 0), "created": (m.get("createdAt") or "")[:10],
               "eos": g.get("eos_token"), "eos_matches": g.get("eos_token") == eos,
               "ctx": g.get("context_length"), "tpl_len": len(tpl),
               "text_exact": tpl == versions[-1]["template"],
               "tpl_hash": hashlib.sha1(tpl.encode()).hexdigest()[:12] if tpl else ""}
        if tpl:
            tdir = OUT / "templates"
            tdir.mkdir(exist_ok=True)
            (tdir / f"{row['tpl_hash']}.jinja").write_text(tpl)
        if not tpl:
            row.update(cls="no_template", diff="", ws_only="", errors="")
        else:
            r = render_all(tpl, g.get("bos_token") or "", g.get("eos_token") or "")
            cls, diff, ws = classify(r, current, older)
            errs = [s for s in SCENARIOS if r[s].startswith(("ERROR", "PARSE_ERROR"))
                    and not current[s].startswith("ERROR")]
            row.update(cls=cls, diff="|".join(diff), ws_only="|".join(ws), errors="|".join(errs))
        writer.writerow(row)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    fields = ["family", "repo", "author", "official", "pure_repack", "downloads",
              "created", "eos", "eos_matches", "ctx", "tpl_len", "text_exact", "tpl_hash", "cls",
              "diff",
              "ws_only", "errors"]
    with open(OUT / "scan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for base in FAMILIES:
            scan_family(base, w)
            f.flush()


if __name__ == "__main__":
    main()
