"""The skill and plugin metadata must load in strict parsers, and every version string must agree."""

import json
import re
from pathlib import Path

import yaml

from gguf_template_check import __version__

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "gguf-template-check" / "SKILL.md"
DIRECTORY = ROOT / "claude-directory"


def test_skill_frontmatter_is_strict_yaml():
    front = SKILL.read_text().split("---")[1]
    meta = yaml.safe_load(front)
    assert meta["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"])
    assert 0 < len(meta["description"]) <= 1024


def test_version_strings_agree():
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text())
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    server = json.loads((ROOT / "server.json").read_text())
    listed = json.loads((DIRECTORY / ".claude-plugin" / "plugin.json").read_text())
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE).group(1)
    versions = {__version__, pyproject, plugin["version"], market["plugins"][0]["version"],
                server["version"], server["packages"][0]["version"], listed["version"]}
    assert versions == {__version__}


def test_readme_carries_the_registry_name():
    server = json.loads((ROOT / "server.json").read_text())
    assert f"<!-- mcp-name: {server['name']} -->" in (ROOT / "README.md").read_text()


def test_directory_skill_matches_the_main_skill():
    assert (DIRECTORY / "skills" / "gguf-template-check" / "SKILL.md").read_text() == SKILL.read_text()


def test_directory_plugin_holds_only_markdown_json_and_png():
    files = [p for p in DIRECTORY.rglob("*") if p.is_file()]
    assert files and all(p.suffix in {".md", ".json", ".png"} for p in files)
    assert sum(p.stat().st_size for p in files if p.suffix != ".png") < 500 * 1024
    assert "mcpServers" not in (DIRECTORY / ".claude-plugin" / "plugin.json").read_text()


def test_skill_shows_no_install_command_or_secret_name():
    text = SKILL.read_text()
    assert not any(word in text for word in ("uvx", "pip install", "HF_TOKEN"))
