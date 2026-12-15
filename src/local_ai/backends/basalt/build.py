"""The Basalt build: the upstream CMake preset workflow, unmodified.

``cmake --preset release`` configures with Ninja and Release into ``build/``; building it
compiles every model architecture (``BASALT_MODELS`` defaults to ``all`` at this revision),
ships the programs into ``bin/`` (engine, ``basalt-bench``, ``basalt-vision``), stamps the
checkout's commit into the benchmark, and runs the ``python_env`` target, which makes the
server's ``.venv`` with ``uv sync --locked`` from the upstream ``pyproject.toml`` and
``uv.lock``.  The stack adds nothing to that flow but the job count (``MAX_JOBS``) and the
state around it.
"""
from __future__ import annotations

from pathlib import Path

from .. import source

ENGINE = "basalt"

ARTIFACTS = (
    "bin/basalt",
    "bin/basalt-bench",
    "bin/basalt-vision",
    ".venv/bin/python",
)

PRESET = "release"

TOOLS = {
    "cmake": "Install CMake 3.30 or newer and re-run ./setup.sh.",
    "ninja": "Install Ninja and re-run ./setup.sh.",
    "nvcc": "Install the CUDA 13 toolkit with nvcc and re-run ./setup.sh.",
    "uv": "Install uv (https://docs.astral.sh/uv/) and re-run ./setup.sh.",
}


def build_config(_directory: Path) -> dict:
    """The inputs that shape the artifacts: the preset's settings and the upstream defaults.

    ``models`` is the ``BASALT_MODELS`` default at the pinned revision, ``python_env`` the
    ``cmake/python_env.cmake`` default that makes ``.venv``, and the peer/NVTX options the
    upstream defaults the preset leaves in place.  The checkout itself is pinned by commit,
    which is what fixes those defaults.
    """
    return {
        "preset": PRESET,
        "generator": "Ninja",
        "build_type": "Release",
        "models": "all",
        "python_env": True,
        "peer_ada": False,
        "peer_ampere": False,
        "nvtx": True,
    }


def build_steps(directory: Path, _commit: str) -> None:
    jobs = source.build_jobs()
    source.run(["cmake", "--preset", PRESET], cwd=directory, what="configuring Basalt")
    source.run(
        ["cmake", "--build", "--preset", PRESET, "-j", str(jobs)],
        cwd=directory,
        what=f"building Basalt (every model) with {jobs} jobs",
    )


def ensure() -> None:
    source.provision(ENGINE, tools=TOOLS, config=build_config, steps=build_steps, artifacts=ARTIFACTS)
