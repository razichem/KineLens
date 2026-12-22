"""Python functions and opt-in extension registry. No plugin discovery on disk."""

from .inference import analyze, predict, example, summary
from .lab import network, experiment, uv_fit
from .iofiles import read_table, save_table, qe_output
from .catalog import NETWORKS, COMPOUNDS

__all__ = [
    "analyze",
    "predict",
    "example",
    "summary",
    "network",
    "experiment",
    "uv_fit",
    "read_table",
    "save_table",
    "qe_output",
    "register",
    "evaluate",
    "NETWORKS",
    "COMPOUNDS",
]
_extensions = {}


def register(name, fn):
    if not callable(fn) or not name or name in _extensions:
        raise ValueError("Invalid or duplicate plugin")
    _extensions[name] = fn


def evaluate(name, result):
    from copy import deepcopy

    return _extensions[name](deepcopy(result))


from .studio import mass, discovery, models, qe_read

__all__ += ["mass", "discovery", "models", "qe_read"]
