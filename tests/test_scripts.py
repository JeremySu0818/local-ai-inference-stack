"""The shell entry points and the packaging around them stay coherent."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tomllib
import unittest

REPO = Path(__file__).resolve().parents[1]


class ShellScriptsTest(unittest.TestCase):
    def test_both_scripts_parse(self):
        for name in ("setup.sh", "start.sh"):
            done = subprocess.run(["bash", "-n", str(REPO / name)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            self.assertEqual(done.returncode, 0, f"{name}: {done.stderr}")

    def test_setup_builds_every_engine_through_its_python_entry_point(self):
        setup = (REPO / "setup.sh").read_text()
        for engine in ("llama_cpp", "edge0", "basalt"):
            self.assertIn(f"-m local_ai.backends.{engine} build", setup)
        self.assertIn("command -v git", setup)
        self.assertNotIn("build.sh", setup)
        self.assertIn("-m scripts.prepare_models", setup)

    def test_start_still_runs_the_router(self):
        start = (REPO / "start.sh").read_text()
        self.assertIn("local_ai.router.app:app_factory", start)

    def test_the_release_archive_installers_are_gone(self):
        for engine in ("llama_cpp", "edge0", "basalt"):
            self.assertFalse((REPO / "src" / "local_ai/backends" / engine / "build.sh").exists())


class PackagingTest(unittest.TestCase):
    def test_versions_and_patches_ship_with_the_package(self):
        pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
        data = pyproject["tool"]["setuptools"]["package-data"]
        self.assertIn("versions.env", data["local_ai.backends"])
        self.assertIn("patches/*.patch", data["local_ai.backends.edge0"])

    def test_the_pinned_revision_file_is_where_the_code_reads_it(self):
        from local_ai.backends import base

        versions = base.backend_versions()
        self.assertIn("LLAMA_CPP_REVISION", versions)


if __name__ == "__main__":
    unittest.main()
