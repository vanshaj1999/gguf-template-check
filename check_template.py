# /// script
# requires-python = ">=3.11"
# dependencies = ["jinja2>=3.1"]
# ///
"""Check if a GGUF model's chat template still matches the official one from its base model.

    uv run check_template.py bartowski/Qwen_Qwen3-8B-GGUF
    uv run check_template.py ./Qwen3-8B-Q4_K_M.gguf --base Qwen/Qwen3-8B
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gguf_template_check import check
from gguf_template_check.cli import main

if __name__ == "__main__":
    check.PROG = "uv run check_template.py"
    sys.exit(main())
