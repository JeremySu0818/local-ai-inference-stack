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
step is idempotent and its result is part of the build identity.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil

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
    revision = source.revision_of(GGML_REVISION_ENGINE)
    if pinned != revision:
        raise SourceError(
            f"EDGE0_GGML_REVISION is {revision}, but this Edge0 revision pins its ggml at "
            f"{pinned or '<unreadable>'} (edge0-strata/third_party/ggml/VERSION.txt); the "
            "ggml revision must follow upstream — set both to the value VERSION.txt names"
        )
    return revision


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


def build_config(directory: Path) -> dict:
    """Every input that shapes the artifacts: dependency revision, build settings, patches."""
    requirements = directory / "edge0-strata" / "requirements.txt"
    return {
        "ggml_revision": source.revision_of(GGML_REVISION_ENGINE),
        "strata": {
            "generator": "Ninja",
            "build_type": "Release",
            "cuda": True,
            "architectures": os.environ.get("STRATA_CUDA_ARCHITECTURES", "native"),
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
        "engine_python": {
            "python": ENGINE_PYTHON,
            "requirements_sha256": source.sha256_file(requirements) if requirements.is_file() else None,
        },
        "patches": {p.name: source.sha256_file(p) for p in sorted(PATCH_DIR.glob("*.patch"))},
        "templates": {
            "threads": _vision_threads(),
            "step": hashlib.sha256(inspect.getsource(patch_templates).encode()).hexdigest(),
        },
    }


def build_steps(directory: Path, _commit: str) -> None:
    ggml_revision = check_ggml_compatibility(directory)
    ggml = directory / GGML_SUBDIR
    source.ensure_repo(ggml, GGML_REVISION_ENGINE)
    source.prepare_tree(ggml, source.resolve_commit(ggml, GGML_REVISION_ENGINE, ggml_revision))

    jobs = source.build_jobs()
    strata = directory / "edge0-strata"
    nvcc = shutil.which("nvcc")
    source.run(
        [
            "cmake", "-S", str(strata), "-B", str(strata / "build"),
            "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_COMPILER={nvcc}",
            f"-DCMAKE_CUDA_ARCHITECTURES={os.environ.get('STRATA_CUDA_ARCHITECTURES', 'native')}",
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


def ensure() -> None:
    source.provision(ENGINE, tools=TOOLS, config=build_config, steps=build_steps, artifacts=ARTIFACTS)
