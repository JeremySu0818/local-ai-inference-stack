"""Basalt backend: Qwen4-35B-A3B and friends on NVIDIA Blackwell GPUs.

Basalt ships as a prebuilt release archive: the engine binary, the Python
server it runs over it, and the server's pinned requirements.  ``build.sh``
fetches the archive into the shared cache and prepares its ``.venv``; the
``serve`` entry point then starts ``bin/basalt serve`` over a cached
``.basalt`` pack, so the router treats it like any other server backend.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..base import Backend, backend_versions, download, repository

VERSION = backend_versions()["BASALT_VERSION"]

KV_TYPES = ("fp16", "int8", "nvfp4", "q4_0", "k8v4", "k8v5")
VISION_MODES = ("off", "dynamic", "cpu")
PLE_IO_MODES = ("direct", "ram")
MAX_RUNNING = 64

RESERVED_ARGS = (
    "--model", "--alias", "--host", "--port", "--python", "--config",
    "--max-context", "--max-running", "--kv", "--vision", "--ple-io",
)


def cache_root() -> Path:
    """The shared cache the release lives in, resolved only when a path is needed.

    The registry imports this package into the router, so ``Path.home()`` must
    not run at import time: a process with no ``HOME`` and no passwd entry for
    its UID would otherwise fail to start even an HTTP-only router.
    """
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")


def source_dir() -> Path:
    """The Basalt release this version expects."""
    return cache_root() / "local-ai-inference-stack" / f"basalt-{VERSION}"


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
