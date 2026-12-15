"""Basalt backend: Qwen4-35B-A3B and friends on NVIDIA Blackwell GPUs.

The engine is built from the pinned upstream revision with its own CMake preset flow:
every model architecture, the programs into ``bin/``, and the server's ``.venv`` made
from the upstream ``pyproject.toml`` and ``uv.lock`` (see build.py).  The ``serve``
entry point then starts ``bin/basalt serve`` over a cached ``.basalt`` pack, so the
router treats it like any other server backend.
"""
from __future__ import annotations

from pathlib import Path

from .. import source
from ..base import Backend, download, repository

KV_TYPES = ("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5")
VISION_MODES = ("off", "dynamic", "cpu")
PLE_IO_MODES = ("direct", "ram")
MAX_RUNNING = 64

RESERVED_ARGS = (
    "--model", "--alias", "--host", "--port", "--python", "--config",
    "--max-context", "--max-running", "--kv", "--vision", "--ple-io",
)


def source_dir() -> Path:
    """The Basalt build this backend launches: the pinned revision's directory."""
    return source.runtime_dir("basalt")


def engine() -> Path:
    """The bin/basalt binary the backend launches."""
    return source_dir() / "bin/basalt"


def serve_python() -> Path:
    """The interpreter the server package runs on."""
    return source_dir() / ".venv/bin/python"


def configure(item: dict) -> dict:
    """Validate one Basalt entry and the fields bin/basalt serve is started with."""
    mid = item["id"]
    repo = repository(item.get("hf_repo", mid), mid)
    pack = item.get("pack")
    if not isinstance(pack, str) or not pack.endswith(".basalt"):
        raise ValueError(f"{mid}: pack must be a .basalt filename")
    context = item.get("context_size")
    if type(context) is not int or context <= 0:
        raise ValueError(f"{mid}: context_size must be a positive integer")
    parallel = item.get("parallel", 1)
    if type(parallel) is not int or not 1 <= parallel <= MAX_RUNNING:
        raise ValueError(f"{mid}: parallel must be an integer from 1 to {MAX_RUNNING}")
    return {
        "cwd": None,
        "hf_repo": repo,
        "pack": pack,
        "context_size": context,
        "parallel": parallel,
    }


def prepare(model) -> None:
    """Put the pack in the shared cache so bin/basalt can open it."""
    download(model.hf_repo, (model.pack,))


BACKEND = Backend(
    name="basalt",
    server="local_ai.backends.basalt",
    endpoints=("chat/completions", "completions", "responses"),
    options={"kv": KV_TYPES, "vision": VISION_MODES, "ple-io": PLE_IO_MODES},
    reserved_args=RESERVED_ARGS,
    configure=configure,
    prepare=prepare,
)
