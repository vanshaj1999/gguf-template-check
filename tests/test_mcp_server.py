"""The MCP server over stdio, with the real mcp client."""

import asyncio
import os
import sys
from pathlib import Path

import pytest
from conftest import write_gguf

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_TOOLS = {"check_gguf_template", "get_official_template", "show_prompt_diff",
                  "find_local_gguf_models", "check_local_gguf_models", "check_llama_server",
                  "fix_gguf_file"}


def _session(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    params = StdioServerParameters(command=sys.executable, args=["-m", "gguf_template_check.server"],
                                   env=env)

    async def run():
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            listed = {t.name for t in tools.tools}
            assert listed == EXPECTED_TOOLS
            write_gguf(tmp_path / "tiny.gguf")
            result = await session.call_tool("find_local_gguf_models",
                                             {"directory": str(tmp_path)})
            assert not result.is_error
            data = result.structured_content or {}
            assert [Path(m["path"]).name for m in data["models"]] == ["tiny.gguf"]
            assert data["models"][0]["has_template"] is True
            error = await session.call_tool("check_gguf_template",
                                            {"model": "/nonexistent/nope.gguf"})
            assert error.is_error
            text = "".join(part.text for part in error.content
                           if getattr(part, "type", "") == "text")
            assert "No such file" in text

    asyncio.run(run())


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_stdio_lists_and_calls_tools(tmp_path):
    _session(tmp_path)
