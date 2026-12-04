"""MCP server: seven stdio tools around the gguf_template_check package."""

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__
from .check import CheckError, check_model, official_template, prompt_diff
from .fix import fix_model
from .local import check_local_models, find_local_models
from .server_check import check_server

server = MCPServer(
    name="gguf-template-check",
    version=__version__,
    instructions=(
        "Use these tools when a local GGUF model ignores or fails tool calls, when llama.cpp, "
        "LM Studio, llama-cpp-python or transformers raises a chat template or Jinja error, when a "
        "llama-server returns HTTP 400 on a tool result, or when the user asks whether a GGUF file "
        "is out of date. The tools compare the template inside a file, a repo or a running server "
        "with every official version from the base model's history on the Hugging Face Hub. "
        "Fixes that work once get_official_template has saved the file: llama-server "
        "--jinja --chat-template-file FILE; transformers tokenizer.chat_template = the file text; "
        "llama-cpp-python Llama(model_path=..., chat_handler=Jinja2ChatFormatter(template=text, "
        "eos_token=..., bos_token=...).to_chat_handler()) from llama_cpp.llama_chat_format; "
        "LM Studio: paste the text into the model's Prompt Template setting. Ollama is not covered."
    ),
)

_READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, open_world_hint=True)
_WRITES_FILE = ToolAnnotations(read_only_hint=False, destructive_hint=True, idempotent_hint=True,
                               open_world_hint=True)
# A fix writes a large new file and refuses to run again, so it is not idempotent
_WRITES_COPY = ToolAnnotations(read_only_hint=False, destructive_hint=True, open_world_hint=True)


def _guard(fn):
    try:
        return fn()
    except CheckError as e:
        raise ToolError(str(e)) from None
    except (OSError, ValueError, RuntimeError) as e:
        raise ToolError(f"{type(e).__name__}: {e}") from None


@server.tool(name="check_gguf_template", annotations=_READ_ONLY)
def check_gguf_template(model: str, base_model: str | None = None) -> dict[str, Any]:
    """Check one GGUF against its base model's official chat template.

    model is a Hugging Face repo id (user/name) or a local .gguf file path. Returns a
    verdict (up_to_date, out_of_date, whitespace_only, edited), the official date it
    matches, one status per test conversation, plain problems, fix commands and a
    one-line summary. official_note explains an official template kept outside the repo
    root, such as Qwen 4's Jinja copy of its Python chat format. To apply a fix, call get_official_template with save_path, then
    start llama-server with --jinja --chat-template-file <that file>.
    """
    return _guard(lambda: check_model(model, base_model))


@server.tool(name="get_official_template", annotations=_WRITES_FILE)
def get_official_template(base_model: str, save_path: str | None = None,
                          overwrite: bool = False) -> dict[str, Any]:
    """The current official chat template of a base model, with its date and repo path.

    save_path writes the template to that file and reports saved_to. An existing file is
    kept unless overwrite is true.
    """
    return _guard(lambda: official_template(base_model, save_path, overwrite))


@server.tool(name="show_prompt_diff", annotations=_READ_ONLY)
def show_prompt_diff(model: str, conversation: str, base_model: str | None = None) -> dict[str, Any]:
    """A unified prompt diff for one test conversation: this file against the current official.

    conversation must be one of: plain, system, multi_turn, tools, system_tools, tool_result,
    thinking_off, history_thinking, reasoning_field, null_content_call, string_args_call,
    parallel_calls, nested_tool_params, multi_turn_tools, empty_tool_result, unicode_text,
    call_without_content_key.
    """
    return _guard(lambda: prompt_diff(model, conversation, base_model))


@server.tool(name="find_local_gguf_models", annotations=_READ_ONLY)
def find_local_gguf_models(directory: str | None = None) -> dict[str, Any]:
    """List local .gguf files, their size, Hub repo, base model and template presence.

    Without directory it scans the well-known LM Studio, llama.cpp and Hugging Face
    cache directories. Shards beyond the first and mmproj files are skipped.
    """
    return _guard(lambda: find_local_models(directory))


@server.tool(name="check_local_gguf_models", annotations=_READ_ONLY)
def check_local_gguf_models(directory: str | None = None) -> dict[str, Any]:
    """Check every local .gguf file against its base model's current official template.

    Without directory it scans the well-known LM Studio, llama.cpp and Hugging Face
    cache directories. Each result holds the path, base model, verdict, the official
    date it matches and plain-words causes. Files with no findable base model are
    listed under errors; one bad file never stops the scan.
    """
    return _guard(lambda: check_local_models(directory))


@server.tool(name="check_llama_server", annotations=_READ_ONLY)
def check_llama_server(url: str = "http://127.0.0.1:8080", base_model: str | None = None) -> dict[str, Any]:
    """Check a running llama-server: its template and the prompts /apply-template builds.

    Two rows are expected differences, not faults: llama.cpp rewrites tool calls whose
    arguments arrive as a string, and it handles the reasoning_content field itself.
    """
    return _guard(lambda: check_server(url, base_model))


@server.tool(name="fix_gguf_file", annotations=_WRITES_COPY)
def fix_gguf_file(path: str, output_path: str | None = None,
                  base_model: str | None = None, force: bool = False) -> dict[str, Any]:
    """Write a fixed copy of a local .gguf file, with the current official template inside it.

    path must be a local .gguf file, not a repo id. output_path defaults to
    <stem>-fixed.gguf next to the source. The copy keeps every tensor byte unchanged;
    only the header changes. Split shards, an existing output and a full disk are
    refused. A file that is already up to date is refused, and so is one whose template
    works where the official one fails, unless force is true. The result reports the
    copy, its base model, the official date and the verdict before and after the fix.
    """
    return _guard(lambda: fix_model(path, output_path, base_model, force))


def main() -> None:
    asyncio.run(server.run_stdio_async())


if __name__ == "__main__":
    main()
