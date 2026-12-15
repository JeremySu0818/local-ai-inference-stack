"""The Edge0 build: three CMake programs, the engine's Python environment and the patches.

What is built, in dependency order, all from the pinned upstream checkout:

* **ggml** — edge0-strata builds its ggml against a llama.cpp commit, not a tag.  The
  revision must be the one the pinned Edge0 revision itself pins in
  ``edge0-strata/third_party/ggml/VERSION.txt``; the build refuses any other value, so the
  dependency always follows upstream's compatibility statement.
* **strata** — the inference engine (``edge0-strata/build/strata``), CUDA on, compiled for
  the GPUs of the machine (``STRATA_CUDA_ARCHITECTURES``, ``native`` by default).
* **the engine environment** — ``edge0-strata/.venv`` from the upstream ``requirements.txt``.
* **strata-vision** — the image encoder the engine starts for picture requests
  (``edge0-strata/build-vision/bin/strata-vision``), CPU-only, reading the pack's mmproj.
* **edge0-infer** — the portal (``edge0-infer/build/cpu/bin/edge0-infer``), with the
  upstream ``cpu`` preset.

Two local patches ride along, both still needed at the pinned revision (upstream offers no
equivalent): ``patches/router-access-log.patch`` takes the per-request record logging out of
the portal, whose output the router already mirrors and logs itself, and
:func:`patch_templates` writes the vision launch section into the engine's launch templates.
The C++ patch is a Git patch that fails loudly when upstream moves the code; the template
step is idempotent and its result is part of the build identity.  The files the patches
touch are the tree's only legitimate drift (``DIRTY_ALLOWED``), and what the engine
environment must import (``PYTHON_MODULES``) is what the build's dependency check verifies.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess

from .. import source
from ..source import SourceError

ENGINE = "edge0"
ENGINE_PYTHON = "3.12"
GGML_REVISION_ENGINE = "edge0_ggml"
GGML_SUBDIR = Path("edge0-strata/third_party/llama.cpp")
PATCH_DIR = Path(__file__).parent / "patches"

ARTIFACTS = (
    "edge0-infer/build/cpu/bin/edge0-infer",
    "edge0-strata/build/strata",
    "edge0-strata/.venv/bin/python",
    "edge0-strata/build-vision/bin/strata-vision",
)

# The tracked files the local patches legitimately differ in: the build lifecycle accepts
# a tree whose only drift is these and resets everything else back to the checkout.
DIRTY_ALLOWED = (
    "edge0-infer/tools/cli/serve.cpp",
    "edge0-infer/tools/cli/serve_delegate_proxy.cpp",
    "edge0-strata/edge0/models/edge0-145b.json",
    "edge0-strata/edge0/models/edge0-120b.json",
)

# What the engine environment must import for strata to run.  The dependency check is a
# smoke import, not a hash of the whole environment: the requirements file itself is
# fixed by the pinned Edge0 commit, so its content needs no pin of its own.
PYTHON_MODULES = ("numpy", "jinja2", "regex", "yaml", "tqdm", "requests", "PIL", "psutil")

TOOLS = {
    "cmake": "Install CMake and re-run ./setup.sh.",
    "ninja": "Install Ninja and re-run ./setup.sh.",
    "nvcc": "Install the CUDA toolkit with nvcc and re-run ./setup.sh.",
    "uv": "Install uv (https://docs.astral.sh/uv/) and re-run ./setup.sh.",
}


def _vision_threads() -> int:
    return max(1, min((os.cpu_count() or 8) // 2, 16))


def patch_templates(directory: Path) -> None:
    """Write the vision launch settings into the engine's launch templates.

    edge0-strata's server starts ``strata-vision`` from the template's ``vision`` section
    and takes pictures with ``--vision``; upstream has no Linux equivalent of the macOS
    setup's vision step, so the stack writes the section itself.  Idempotent: the section
    is replaced whole and ``--vision`` is appended at most once.
    """
    vision = {
        "exe": "${STRATA_DIR}/build-vision/bin/strata-vision",
        "mmproj": "${MODEL_DIR}/mmproj-BF16.gguf",
        "model": "${MODEL_DIR}/model-skeleton.gguf",
        "gpu": False,
        "max_tokens": 1024,
        "threads": _vision_threads(),
    }
    for name in ("edge0-145b.json", "edge0-120b.json"):
        path = directory / "edge0-strata" / "edge0" / "models" / name
        config = json.loads(path.read_text(encoding="utf-8"))
        if "--vision" not in config["args"]:
            config["args"].append("--vision")
        config["vision"] = vision
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def check_ggml_compatibility(directory: Path) -> str:
    """The ggml revision must be the one the pinned Edge0 revision itself pins."""
    version_file = directory / "edge0-strata" / "third_party" / "ggml" / "VERSION.txt"
    if not version_file.is_file():
        raise SourceError(
            f"{version_file} is missing from the Edge0 checkout; the build tree is incomplete — "
            "run ./setup.sh again"
        )
    fields = version_file.read_text(encoding="utf-8").split()
    pinned = fields[0] if fields else ""
    _revision, commit = source.resolve_pins(GGML_REVISION_ENGINE)
    if pinned != commit:
        raise SourceError(
            f"EDGE0_GGML_REVISION is {commit}, but this Edge0 revision pins its ggml at "
            f"{pinned or '<unreadable>'} (edge0-strata/third_party/ggml/VERSION.txt); the "
            "ggml revision must follow upstream — set both to the value VERSION.txt names"
        )
    return commit


def _compute_capabilities() -> list[str]:
    """The machine's GPU compute capabilities as CMake architecture numbers (sm_12.0 -> "120")."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode != 0:
        return []
    capabilities = {line.strip().replace(".", "") for line in done.stdout.splitlines()}
    return sorted((cap for cap in capabilities if cap.isdigit()), key=int)


def _gpu_architectures() -> str:
    """The CUDA architectures the strata build targets — part of the build identity.

    ``STRATA_CUDA_ARCHITECTURES`` wins when it names architectures explicitly.  Unset or
    ``native`` resolves to the machine's actual GPUs, so the identity records what was
    compiled for rather than the word "native" and a toolkit or driver change that
    alters the target rebuilds instead of reusing a stale build.  Without a working
    nvidia-smi the literal "native" is the identity; CMake resolves it at configure time.
    """
    configured = os.environ.get("STRATA_CUDA_ARCHITECTURES", "").strip()
    if configured and configured.lower() != "native":
        return configured
    capabilities = _compute_capabilities()
    return ",".join(capabilities) if capabilities else "native"


def runtime_dependencies(directory: Path) -> bool:
    """The engine environment imports everything strata needs at run time.

    File hashes cannot see a half-installed or broken ``.venv``; this is the build's
    dependency check, run after the build and before publishing, and on every trusted
    build the lifecycle reuses.
    """
    python = directory / "edge0-strata" / ".venv" / "bin" / "python"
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


def apply_patches(directory: Path) -> None:
    """Apply the stack's Git patches to the pristine checkout; upstream drift fails loudly."""
    for patch in sorted(PATCH_DIR.glob("*.patch")):
        done = source.git(directory, "apply", "--check", str(patch), check=False)
        if done.returncode != 0:
            raise SourceError(
                f"{patch.name} does not apply to this Edge0 revision: "
                f"{(done.stderr or done.stdout).strip()}\n"
                "Upstream moved the patched code: refresh the patch under "
                "src/local_ai/backends/edge0/patches/ or move EDGE0_REVISION in versions.env."
            )
        source.git(directory, "apply", str(patch))


def build_config(architectures: str | None = None) -> dict:
    """Every input that shapes the artifacts: dependency commit, build settings, patches.

    Checkout-independent by contract: the build key — and with it the isolated build
    directory — is computed before anything is cloned.  The requirements file gets no
    hash of its own; the pinned Edge0 commit fixes its content.
    """
    return {
        "ggml_commit": source.resolve_pins(GGML_REVISION_ENGINE)[1],
        "strata": {
            "generator": "Ninja",
            "build_type": "Release",
            "cuda": True,
            "architectures": architectures if architectures is not None else _gpu_architectures(),
            "target": "strata",
        },
        "vision": {
            "generator": "Ninja",
            "build_type": "Release",
            "llama_dir": str(GGML_SUBDIR),
            "cuda": False,
            "portable": False,
            "target": "strata-vision",
        },
        "infer": {"preset": "cpu", "target": "edge0-infer"},
        "engine_python": {"python": ENGINE_PYTHON},
        "patches": {p.name: source.sha256_file(p) for p in sorted(PATCH_DIR.glob("*.patch"))},
        "templates": {
            "threads": _vision_threads(),
            "step": hashlib.sha256(inspect.getsource(patch_templates).encode()).hexdigest(),
        },
    }


def build_steps(directory: Path, _commit: str, architectures: str | None = None) -> None:
    ggml_commit = check_ggml_compatibility(directory)
    ggml = directory / GGML_SUBDIR
    source.ensure_repo(ggml, GGML_REVISION_ENGINE, ggml_commit)
    source.prepare_tree(ggml, ggml_commit)

    jobs = source.build_jobs()
    strata = directory / "edge0-strata"
    nvcc = shutil.which("nvcc")
    source.run(
        [
            "cmake", "-S", str(strata), "-B", str(strata / "build"),
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            "-DCMAKE_CUDA_ARCHITECTURES="
            + (architectures if architectures is not None else _gpu_architectures()),
            "-DSTRATA_ENABLE_CUDA=ON",
            f"-DSTRATA_GGML_DIR={ggml}",
        ],
        what="configuring edge0-strata",
    )
    source.run(
        ["cmake", "--build", str(strata / "build"), "--target", "strata", "-j", str(jobs)],
        what=f"building edge0-strata with {jobs} jobs",
    )

    venv = strata / ".venv"
    if venv.is_dir() and not runtime_dependencies(directory):
        # An interrupted uv run can leave a directory with no interpreter or half the
        # requirements; --allow-existing would reuse that broken state, so drop it and
        # let the steps below rebuild from the pinned requirements file.
        shutil.rmtree(venv)
    source.run(
        ["uv", "venv", "--python", ENGINE_PYTHON, "--allow-existing", str(venv)],
        what="creating the engine environment",
    )
    source.run(
        [
            "uv", "pip", "install",
            "--python", str(venv / "bin" / "python"),
            "-r", str(strata / "requirements.txt"),
        ],
        what="installing the engine requirements",
    )

    apply_patches(directory)
    patch_templates(directory)

    source.run(
        [
            "cmake", "-S", str(strata / "tools" / "vision"), "-B", str(strata / "build-vision"),
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DLLAMA_DIR={ggml}",
            "-DSTRATA_VISION_CUDA=OFF",
            "-DSTRATA_PORTABLE=OFF",
        ],
        what="configuring strata-vision",
    )
    source.run(
        ["cmake", "--build", str(strata / "build-vision"), "--target", "strata-vision", "-j", str(jobs)],
        what=f"building strata-vision with {jobs} jobs",
    )

    infer = directory / "edge0-infer"
    source.run(["cmake", "--preset", "cpu"], cwd=infer, what="configuring edge0-infer")
    source.run(
        ["cmake", "--build", "--preset", "cpu", "--target", "edge0-infer", "-j", str(jobs)],
        cwd=infer,
        what=f"building edge0-infer with {jobs} jobs",
    )


def build_artifacts(_directory: Path) -> tuple[str, ...]:
    """Edge0's build-tree libraries are static; the named programs are the artifacts."""
    return ARTIFACTS


def ensure() -> None:
    architectures = _gpu_architectures()  # once: the identity and the build must agree
    source.provision(
        ENGINE,
        tools=TOOLS,
        config=lambda: build_config(architectures),
        steps=lambda directory, commit: build_steps(directory, commit, architectures),
        artifacts=build_artifacts,
        verify=runtime_dependencies,
        dirty_allowed=DIRTY_ALLOWED,
    )
