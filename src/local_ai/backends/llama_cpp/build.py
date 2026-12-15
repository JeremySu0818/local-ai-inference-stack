"""The llama.cpp build: upstream CMake with Ninja, CUDA on, Release, the llama-server target.

The flags and the target are the ones the deployment has always used; the revision, the
checkout, the lock and the state around them come from :mod:`local_ai.backends.source`.
"""
from __future__ import annotations

from pathlib import Path

from .. import source

ENGINE = "llama_cpp"

ARTIFACT = "build/bin/llama-server"

# The CUDA build settings the stack keeps: CUDA on, the embedded UI off, Release, Ninja.
CONFIGURE = (
    "-G", "Ninja",
    "-DGGML_CUDA=ON",
    "-DLLAMA_BUILD_UI=OFF",
    "-DLLAMA_USE_PREBUILT_UI=OFF",
    "-DCMAKE_BUILD_TYPE=Release",
)
TARGET = "llama-server"

TOOLS = {
    "cmake": "Install CMake 3.14 or newer and re-run ./setup.sh.",
    "ninja": "Install Ninja and re-run ./setup.sh.",
    "nvcc": "Install the CUDA toolkit with nvcc and re-run ./setup.sh.",
    "ldd": "ldd ships with glibc; a system without it cannot verify the build.",
}


def build_config() -> dict:
    """The inputs that shape the artifacts: nothing here depends on the checkout."""
    return {"configure": list(CONFIGURE), "target": TARGET}


def build_artifacts(directory: Path) -> tuple[str, ...]:
    """The server and every shared library the build produced that it loads.

    On Linux llama.cpp builds its libraries shared by default and the server finds them
    through a RUNPATH beside itself; they are artifacts too and must be verified with
    the binary, or a corrupt library would ride along unremarked.
    """
    server = directory / ARTIFACT
    if not server.is_file():
        return (ARTIFACT,)  # the record step reports the missing artifact
    return (ARTIFACT,) + source.local_shared_libraries(server, directory)


def build_steps(directory: Path, _commit: str) -> None:
    jobs = source.build_jobs()
    build = directory / "build"
    source.run(
        ["cmake", "-S", str(directory), "-B", str(build), *CONFIGURE],
        what="configuring llama.cpp",
    )
    source.run(
        ["cmake", "--build", str(build), "--target", TARGET, "-j", str(jobs)],
        what=f"building llama-server with {jobs} jobs",
    )


def ensure() -> None:
    source.provision(
        ENGINE, tools=TOOLS, config=build_config, steps=build_steps, artifacts=build_artifacts,
    )
