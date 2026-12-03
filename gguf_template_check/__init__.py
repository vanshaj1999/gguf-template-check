"""gguf-template-check: is your GGUF's chat template the official one?"""

from .check import CheckError, check_model, official_template, prompt_diff
from .local import detect_base, find_local_models
from .server_check import check_server

__version__ = "0.3.0"


__all__ = [
    "CheckError",
    "__version__",
    "check_model",
    "check_server",
    "detect_base",
    "find_local_models",
    "official_template",
    "prompt_diff",
]
