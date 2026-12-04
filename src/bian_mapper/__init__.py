"""
bian-mapper — map free-text banking requirements to BIAN v14 Service Domains.

    from bian_mapper import map_requirement
    result = map_requirement("Customer instruction to execute a transaction periodically")
"""

__version__ = "0.1.1"

# Ollama model the package calls by default. Override with BIAN_MODEL or --model.
# TODO before publishing: set to your Ollama namespace, e.g. "<user>/bian-qwen3-4b".
DEFAULT_MODEL = "goutham200589/bian-qwen3-4b"

from .mapper import map_requirement  # noqa: E402
from .retrieval import retrieve_candidates  # noqa: E402

__all__ = ["map_requirement", "retrieve_candidates", "DEFAULT_MODEL", "__version__"]
