"""The Basalt build: the upstream CMake preset workflow, unmodified.

``cmake --preset release`` configures with Ninja and Release into ``build/``; building it
compiles every model architecture (``BASALT_MODELS`` defaults to ``all`` at this revision),
ships the programs into ``bin/`` (engine, ``basalt-bench``, ``basalt-vision``), stamps the
checkout's commit into the benchmark, and runs the ``python_env`` target, which makes the
server's ``.venv`` with ``uv sync --locked`` from the upstream ``pyproject.toml`` and
``uv.lock``.  The stack adds nothing to that flow but the job count (``MAX_JOBS``), a dependency check
on the server environment (``PYTHON_MODULES``), and the state around it: a ``.venv``
that is not usable is dropped before the build so the ``python_env`` target re-syncs it
from the upstream ``uv.lock``.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

from .. import source

ENGINE = "basalt"

ARTIFACTS = (
    "bin/basalt",
    "bin/basalt-bench",
    "bin/basalt-vision",
    ".venv/bin/python",
)

PRESET = "release"

# What the server environment must import for ``serve.server`` to start.  The dependency
# check is a smoke import, not a hash of the whole environment: uv.lock fixes the
# environment's content, so the check verifies the environment actually works.
PYTHON_MODULES = ("numpy", "jinja2", "markupsafe", "regex", "yaml", "tqdm", "PIL", "pypdf", "psutil")

TOOLS = {
    "cmake": "Install CMake 3.30 or newer and re-run ./setup.sh.",
    "ninja": "Install Ninja and re-run ./setup.sh.",
    "nvcc": "Install the CUDA 13 toolkit with nvcc and re-run ./setup.sh.",
    "uv": "Install uv (https://docs.astral.sh/uv/) and re-run ./setup.sh.",
}


def build_config() -> dict:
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


def runtime_dependencies(directory: Path) -> bool:
    """The server environment imports everything ``serve.server`` needs at start-up.

    File hashes cannot see a half-synced or broken ``.venv``; this is the build's
    dependency check, run after the build and before publishing, and on every trusted
    build the lifecycle reuses.
    """
    python = directory / ".venv" / "bin" / "python"
    if not python.is_file():
        return False
    try:
        done = subprocess.run(
            [str(python), "-c", f"import {', '.join(PYTHON_MODULES)}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except OSError:
        return False
    return done.returncode == 0


def build_steps(directory: Path, _commit: str) -> None:
    jobs = source.build_jobs()
    venv = directory / ".venv"
    if venv.is_dir() and not runtime_dependencies(directory):
        # An interrupted uv sync can leave a directory with no interpreter or half the
        # packages; reuse would carry that state forward, so drop it and let the
        # python_env target re-sync from the upstream uv.lock.
        shutil.rmtree(venv)
    source.run(["cmake", "--preset", PRESET], cwd=directory, what="configuring Basalt")
    source.run(
        ["cmake", "--build", "--preset", PRESET, "-j", str(jobs)],
        cwd=directory,
        what=f"building Basalt (every model) with {jobs} jobs",
    )


def build_artifacts(_directory: Path) -> tuple[str, ...]:
    """Basalt's programs are self-contained; the named binaries and venv are the artifacts."""
    return ARTIFACTS


def ensure() -> None:
    source.provision(
        ENGINE,
        tools=TOOLS,
        config=build_config,
        steps=build_steps,
        artifacts=build_artifacts,
        verify=runtime_dependencies,
    )
