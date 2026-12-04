"""Command line interface. Default output matches the original check_template.py."""

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

from . import local
from .check import CheckError, check_model, official_template, prompt_diff
from .fix import fix_model
from .server_check import check_server


def _parse(argv=None):
    ap = argparse.ArgumentParser(
        description="Check if a GGUF model's chat template still matches the official one from its "
                    "base model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
               "  gguf-template-check bartowski/Qwen_Qwen3-8B-GGUF\n"
               "  gguf-template-check ./Qwen3-8B-Q4_K_M.gguf --base Qwen/Qwen3-8B\n"
               "  gguf-template-check ./Qwen3-8B-Q4_K_M.gguf --fix\n"
               "  gguf-template-check --server http://127.0.0.1:8080\n"
               "  gguf-template-check --list-local\n"
               "  gguf-template-check --check-local ~/models")
    ap.add_argument("model", nargs="?", help="a Hugging Face GGUF repo (user/name) or a local .gguf file")
    ap.add_argument("--base", help="base model repo, if it can't be found automatically")
    ap.add_argument("--save", metavar="FILE", help="write the current official template to FILE")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--diff", metavar="CONVERSATION",
                    help="print a unified prompt diff for one conversation")
    ap.add_argument("--server", metavar="URL", help="check a running llama-server instead")
    ap.add_argument("--list-local", nargs="?", const="", metavar="DIR",
                    help="list GGUF files in the well-known model directories, or in DIR")
    ap.add_argument("--check-local", nargs="?", const="", metavar="DIR",
                    help="check every GGUF file in the well-known model directories, or in DIR")
    ap.add_argument("--fix", action="store_true",
                    help="write a fixed copy of a local .gguf file, with the official template")
    ap.add_argument("--output", metavar="FILE", help="where --fix writes the copy (default: <name>-fixed.gguf)")
    ap.add_argument("--force", action="store_true",
                    help="let --fix replace a template that works where the official one fails")
    args = ap.parse_args(argv)
    if not args.model and args.list_local is None and args.check_local is None and not args.server:
        ap.error("the following arguments are required: model")
    if args.diff and not args.model:
        ap.error("--diff needs a model")
    if args.fix and not args.model:
        ap.error("--fix needs a local .gguf file")
    modes = [name for name, on in (("--fix", args.fix), ("--server", args.server),
                                   ("--list-local", args.list_local is not None),
                                   ("--check-local", args.check_local is not None), ("--diff", args.diff)) if on]
    if len(modes) > 1:
        ap.error(f"{' and '.join(modes)} can't be used together")
    if (args.list_local is not None or args.check_local is not None) and args.model:
        ap.error("--list-local and --check-local scan folders, so leave out the model")
    if (args.output or args.force) and not args.fix:
        ap.error("--output and --force only work with --fix")
    if args.fix and args.save:
        ap.error("--fix writes a fixed copy; use --save on its own to save the template file")
    return args


def _print_verdict(res, label="Result"):
    head = f"{label:10}"
    if res["verdict"] == "up_to_date":
        print(f"{head}UP TO DATE. It builds the same prompt as the current official template.")
    elif res["verdict"] == "out_of_date":
        print(f"{head}OUT OF DATE. It matches the official template from "
              f"{res['matches_official_from']}.")
        print(f"          {res['base_model']} has changed it since then "
              f"(latest change {res['current_official_from']}).")
    elif res["verdict"] == "whitespace_only":
        print(f"{head}WHITESPACE ONLY. Same prompt apart from spaces and line breaks.")
    else:
        print(f"{head}DIFFERENT. It matches no official version, so someone edited it.")


def _print_problems(res):
    if res.get("causes"):
        print("\nWhy")
        for c in res["causes"]:
            print(textwrap.fill(f"{c['cause']} {c['effect']}", width=88,
                                initial_indent="  ", subsequent_indent="  "))
    if res["problems"]:
        print("\nWhat it means")
        for line in res["problems"]:
            print(textwrap.fill(line, width=88, initial_indent="  ", subsequent_indent="  "))
    if res["fix"]:
        print("\nFix       Use the official template instead of the one inside the file:")
        for cmd in res["fix"]:
            print(f"            {cmd}")


def _base_line(res) -> str:
    note = "  (detected from the file; pass --base if this is wrong)" if res["base_from"].startswith("detected") else ""
    return f"Base      {res['base_model']}{note}"


def _note_lines(note: str) -> str:
    return textwrap.fill(note, 100, initial_indent="Note      ", subsequent_indent=" " * 10) + "\n" if note else ""


def _print_check(res):
    print(f"Checking  {res['model']}\n{_base_line(res)}")
    print(f"Official  {res['official_versions']} template version(s), "
          f"the current one from {res['current_official_from']}")
    print(_note_lines(res.get("official_note", "")))
    _print_verdict(res)
    print(f"\n{'Test conversation':36} This file vs current official")
    for row in res["conversations"]:
        print(f"  {row['label']:34} {row['status']}")
    _print_problems(res)


def _print_server(res):
    print(f"Checking  llama-server at {res['server']['url']}")
    print(f"Model     {res['server']['model_path']}")
    print(_base_line(res))
    print(f"Build     {res['server']['build']}")
    print(f"Official  {res['official_versions']} template version(s), "
          f"the current one from {res['current_official_from']}")
    print(_note_lines(res.get("official_note", "")))
    print(f"Server    {'OK' if res['server_ok'] else 'PROBLEM'}. {res['server_summary']}")
    _print_verdict(res, "Template")
    print(f"\n{'Engine conversation':36} llama-server vs current official")
    for row in res["engine_conversations"]:
        print(f"  {row['label']:34} {row['status']}")
    print(f"\n{'Test conversation':36} Its template in Python Jinja vs current official")
    for row in res["conversations"]:
        print(f"  {row['label']:34} {row['status']}")
    _print_problems(res)


def _print_local(res):
    if not res["searched"]:
        print("No GGUF model directories found. Pass one: --list-local ~/models")
        return
    print("Searched:")
    for d in res["searched"]:
        print(f"  {d}")
    print(f"\n{'Path':64} {'GB':>5}  {'Hub repo':34} {'Base model':30} Template")
    for m in res["models"]:
        hub = m["hub_repo"] or "-"
        base = m["base_model"] or "-"
        tpl = "yes" if m["has_template"] else "no"
        print(f"{m['path'][:64]:64} {m['size_gb']:>5}  {hub[:34]:34} {base[:30]:30} {tpl}")
    skipped = res["skipped"]
    bits = [f"{skipped['shard']} shard files", f"{skipped['mmproj']} mmproj files",
            f"{skipped['unreadable']} unreadable files"]
    if skipped["beyond_max_files"]:
        bits.append(f"{skipped['beyond_max_files']} past the file limit")
    print(f"\n{len(res['models'])} model(s), skipped " + ", ".join(bits))


_HUMAN_VERDICTS = {"up_to_date": "up to date", "out_of_date": "out of date", "edited": "edited",
                   "whitespace_only": "whitespace only"}


def _print_check_local(res):
    if not res["searched"]:
        print("No GGUF model directories found. Pass one: --check-local ~/models")
        return
    print("Searched:")
    for d in res["searched"]:
        print(f"  {d}")
    def short(path: str) -> str:
        for root in res["searched"]:
            if path.startswith(root.rstrip("/\\") + os.sep):
                path = os.path.relpath(path, root)
                break
        return path if len(path) <= 64 else "..." + path[-61:]

    print(f"\n{'Path':64} {'Base model':30} {'Verdict':16} Since")
    for r in res["results"]:
        verdict = _HUMAN_VERDICTS[r["verdict"]]
        since = r["matches_official_from"] or "-"
        print(f"{short(r['path']):64} {r['base_model'][:30]:30} {verdict:16} {since}")
    for e in res["errors"]:
        print(f"\n{short(e['path'])}\n  {e['error']}")
    print(f"\n{res['summary']}")


def _print_diff(res):
    print(f"Diff      {res['label']}")
    print(f"Status    {res['status']}\n")
    if res["diff"]:
        print(res["diff"], end="\n" if not res["diff"].endswith("\n") else "")


def _print_fix(res):
    size_gb = Path(res["output"]).stat().st_size / 2**30
    print(f"Source    {res['source']}")
    print(f"Copy      {res['output']}")
    print(f"Base      {res['base_model']}")
    print(f"Template  the official one from {res['official_from']}")
    print(f"Size      {size_gb:.2f} GB")
    print(f"Result    the copy is {_HUMAN_VERDICTS.get(res['verdict_after'], res['verdict_after'])}")


def _save(args, base, quiet=False):
    if not args.save:
        return
    official_template(base, args.save)
    if not quiet:
        print(f"\nSaved the current official template to {args.save}")


def _run(args) -> int:
    if args.list_local is not None:
        res = local.find_local_models(args.list_local or None)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_local(res)
        return 0
    if args.check_local is not None:
        res = local.check_local_models(args.check_local or None)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_check_local(res)
        if res["errors"] and not res["results"]:
            return 2
        return 1 if any(r["verdict"] in ("out_of_date", "edited") for r in res["results"]) else 0
    if args.server:
        res = check_server(args.server, base=args.base)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_server(res)
        _save(args, res["base_model"], quiet=args.json)
        return 0 if res["server_ok"] else 1
    if args.fix:
        res = fix_model(args.model, args.output, base=args.base, force=args.force)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_fix(res)
        return 0 if res["verdict_after"] in ("up_to_date", "whitespace_only") else 1
    if args.diff:
        res = prompt_diff(args.model, args.diff, base=args.base)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            _print_diff(res)
        return 0 if res["status"] in ("same", "whitespace only") else 1
    res = check_model(args.model, base=args.base)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        _print_check(res)
    _save(args, res["base_model"], quiet=args.json)
    return 0 if res["verdict"] in ("up_to_date", "whitespace_only") else 1


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        return _run(args)
    except CheckError as e:
        print(e, file=sys.stderr)
        return 2
    except (OSError, ValueError, RuntimeError) as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 2
