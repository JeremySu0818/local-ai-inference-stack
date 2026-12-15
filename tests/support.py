"""Shared fixtures: an isolated cache root and a local stand-in for an upstream repository."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock


def git(cwd: Path, *args: str) -> str:
    """Run git in a fixture repository; a failure is a test failure."""
    done = subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if done.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} in {cwd}: {(done.stderr or done.stdout).strip()}")
    return done.stdout.strip()


class FakeUpstream:
    """A local repository that stands in for an engine upstream: commits and tags on demand."""

    def __init__(self, root: Path):
        self.repo = root / "upstream"
        git(root, "init", "-q", str(self.repo))
        git(self.repo, "config", "user.name", "fixture")
        git(self.repo, "config", "user.email", "fixture@invalid")
        # Fetching an unadvertised commit by SHA, the way GitHub serves one.
        git(self.repo, "config", "uploadpack.allowAnySHA1InWant", "true")
        self._count = 0

    def commit(self, name: str = "file.txt", content: str | None = None) -> str:
        self._count += 1
        (self.repo / name).write_text(
            content if content is not None else f"revision {self._count}\n"
        )
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-qm", f"commit {self._count}")
        return git(self.repo, "rev-parse", "HEAD")

    def tag(self, name: str, at: str | None = None, move: bool = False, annotated: bool = True) -> None:
        # Annotated by default: real release tags are, and only the peeled line of an
        # annotated tag is the commit (the direct line is the tag object).
        args = ["tag"]
        if move:
            args.append("-f")
        if annotated:
            args += ["-a", "-m", f"{name} tag"]
        args.append(name)
        if at is not None:
            args.append(at)
        git(self.repo, *args)

    @property
    def url(self) -> str:
        return f"file://{self.repo}"


class IsolatedTestCase(unittest.TestCase):
    """A temporary HOME and XDG_CACHE_HOME, so nothing can reach the real cache."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="localai-test-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self._saved_env = {}
        for key in ("XDG_CACHE_HOME", "HOME"):
            self._saved_env[key] = os.environ.get(key)
        os.environ["XDG_CACHE_HOME"] = str(self.tmp / "cache")
        os.environ["HOME"] = str(self.tmp / "home")
        (self.tmp / "home").mkdir()
        self.addCleanup(self._restore_env)

        from local_ai.backends import source

        # A fixture toolchain keeps the build keys deterministic and the tests fast;
        # the real toolchain() is exercised by its own tests.
        toolchain = mock.patch.object(
            source,
            "toolchain",
            return_value={"cc": "fixture cc 1.0", "c++": "fixture c++ 1.0", "nvcc": "fixture nvcc 1.0"},
        )
        toolchain.start()
        self.addCleanup(toolchain.stop)
        # Retries stay instant: no test may spend seconds waiting on a dead remote.
        delay = mock.patch.object(source, "RETRY_DELAY_SECONDS", 0)
        delay.start()
        self.addCleanup(delay.stop)

    def _restore_env(self) -> None:
        for key, value in self._saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def isolated_source(self, engine: str, upstream: FakeUpstream) -> None:
        """Point one source engine at a fixture upstream, restored after the test."""
        from local_ai.backends import source

        existed = engine in source.REPOSITORIES
        previous = source.REPOSITORIES.get(engine)
        source.REPOSITORIES[engine] = upstream.url

        def restore():
            if existed:
                source.REPOSITORIES[engine] = previous
            else:
                source.REPOSITORIES.pop(engine, None)

        self.addCleanup(restore)
