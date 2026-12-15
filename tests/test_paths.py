"""Cache layout, the published pointer, runtime path selection and import safety."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

from local_ai.backends import base, source
from .support import IsolatedTestCase


class CacheRootTest(IsolatedTestCase):
    def test_xdg_cache_home_wins(self):
        self.assertEqual(
            source.cache_root(), Path(os.environ["XDG_CACHE_HOME"]) / "local-ai-inference-stack"
        )

    def test_home_is_the_fallback(self):
        os.environ.pop("XDG_CACHE_HOME")
        self.assertEqual(source.cache_root(), Path(os.environ["HOME"]) / ".cache" / "local-ai-inference-stack")


class RevisionDirTest(IsolatedTestCase):
    def test_the_layout_is_sources_engine_revision(self):
        root = source.cache_root()
        self.assertEqual(source.revision_dir("llama_cpp", "v1.1.1"), root / "sources" / "llama_cpp" / "v1.1.1")
        self.assertEqual(source.revision_dir("edge0", "v0.3.2"), root / "sources" / "edge0" / "v0.3.2")
        self.assertEqual(
            source.revision_dir("basalt", "1a6de9db102d85729b94e5009e62c3b65207be3d"),
            root / "sources" / "basalt" / "1a6de9db102d85729b94e5009e62c3b65207be3d",
        )

    def test_the_default_revision_comes_from_versions_env(self):
        values = base.backend_versions()
        self.assertEqual(source.revision_dir("llama_cpp"), source.revision_dir("llama_cpp", values["LLAMA_CPP_REVISION"]))
        self.assertEqual(source.revision_dir("edge0"), source.revision_dir("edge0", values["EDGE0_REVISION"]))

    def test_an_odd_revision_gets_a_filesystem_safe_slug(self):
        root = source.cache_root()
        self.assertEqual(source.revision_dir("llama_cpp", "feature/x"), root / "sources" / "llama_cpp" / "feature_x")


class PublishedPointerTest(IsolatedTestCase):
    def test_publish_writes_a_record_and_unpublish_removes_it(self):
        revision = self.tmp / "rev"
        source.publish(revision, "llama_cpp", "v1.1.1", "a" * 40, "k" * 64)
        record = source.read_published(revision)
        self.assertEqual(record["engine"], "llama_cpp")
        self.assertEqual(record["revision"], "v1.1.1")
        self.assertEqual(record["commit"], "a" * 40)
        self.assertEqual(record["key"], "k" * 64)
        self.assertIsInstance(record["published_at"], int)
        # The rename leaves no temporary file behind: readers see one whole record.
        self.assertEqual(list(revision.glob("published.json.tmp*")), [])
        source.unpublish(revision)
        self.assertIsNone(source.read_published(revision))
        source.unpublish(revision)  # an absent pointer is not an error

    def test_a_pointer_that_is_not_a_record_reads_as_absent(self):
        revision = self.tmp / "rev"
        revision.mkdir()
        for content in ("{not json", json.dumps(["a list"]), json.dumps({"key": ""}), json.dumps({"revision": "v1"})):
            (revision / source.PUBLISHED_FILE).write_text(content)
            self.assertIsNone(source.read_published(revision), content)
        self.assertIsNone(source.read_published(revision / "missing"))


class RuntimeDirTest(IsolatedTestCase):
    def test_without_any_directory_it_names_the_revision_path(self):
        revision = source.revision_dir("llama_cpp")
        self.assertFalse(revision.exists())
        self.assertEqual(source.runtime_dir("llama_cpp"), revision)

    def test_the_legacy_install_serves_while_the_revision_has_no_directory(self):
        legacy = source.cache_root() / source.LEGACY_DIRS["llama_cpp"]
        legacy.mkdir(parents=True)
        self.assertEqual(source.runtime_dir("llama_cpp"), legacy)

    def test_an_existing_revision_directory_never_falls_back_to_legacy(self):
        # The regression this guards: a revision directory without a published build
        # must fail loudly on its own path, never silently serve another version.
        revision = source.revision_dir("llama_cpp")
        revision.mkdir(parents=True)
        legacy = source.cache_root() / source.LEGACY_DIRS["llama_cpp"]
        legacy.mkdir(parents=True)
        self.assertEqual(source.runtime_dir("llama_cpp"), revision)

    def test_the_published_build_serves(self):
        revision = source.revision_dir("llama_cpp")
        build = revision / "builds" / ("k" * 64)
        build.mkdir(parents=True)
        source.publish(revision, "llama_cpp", "v1.1.1", "a" * 40, "k" * 64)
        self.assertEqual(source.runtime_dir("llama_cpp"), build)

    def test_an_unreadable_pointer_fails_loudly_on_the_revision_path(self):
        revision = source.revision_dir("llama_cpp")
        revision.mkdir(parents=True)
        (revision / source.PUBLISHED_FILE).write_text("{not json")
        self.assertEqual(source.runtime_dir("llama_cpp"), revision)

    def test_a_pointer_to_a_missing_build_fails_loudly(self):
        revision = source.revision_dir("llama_cpp")
        source.publish(revision, "llama_cpp", "v1.1.1", "a" * 40, "k" * 64)  # no build dir
        self.assertEqual(source.runtime_dir("llama_cpp"), revision)

    def test_each_engine_falls_back_to_its_own_legacy_directory(self):
        for engine, name in source.LEGACY_DIRS.items():
            (source.cache_root() / name).mkdir(parents=True)
            self.assertEqual(source.runtime_dir(engine), source.cache_root() / name, engine)

    def test_an_engine_without_a_legacy_entry_gets_its_revision_path(self):
        with mock.patch.object(source, "revision_of", return_value="v0"):
            self.assertEqual(source.runtime_dir("test_engine"), source.revision_dir("test_engine", "v0"))

    def test_an_unknown_engine_has_no_revision(self):
        with self.assertRaises(source.SourceError):
            source.revision_of("not_an_engine")


class BackendPathTest(IsolatedTestCase):
    """The backends resolve their binaries through the shared mechanism."""

    def test_backend_paths_follow_the_resolved_directory(self):
        from local_ai.backends import basalt, edge0, llama_cpp

        for module in (llama_cpp, edge0, basalt):
            self.assertEqual(module.source_dir(), source.runtime_dir(module_source_engine(module)))

    def test_binary_layout_is_the_same_for_managed_and_legacy_directories(self):
        from local_ai.backends import basalt, edge0, llama_cpp

        # The legacy installs and the source builds share the in-tree layout, so one
        # relative layout serves both generations of directory.
        self.assertEqual(str(llama_cpp.server_path()).endswith("build/bin/llama-server"), True)
        self.assertEqual(str(edge0.infer()).endswith("edge0-infer/build/cpu/bin/edge0-infer"), True)
        self.assertEqual(str(edge0.strata()).endswith("edge0-strata/build/strata"), True)
        self.assertEqual(str(edge0.strata_python()).endswith("edge0-strata/.venv/bin/python"), True)
        self.assertEqual(str(edge0.vision()).endswith("edge0-strata/build-vision/bin/strata-vision"), True)
        self.assertEqual(str(basalt.engine()).endswith("bin/basalt"), True)
        self.assertEqual(str(basalt.serve_python()).endswith(".venv/bin/python"), True)


def module_source_engine(module) -> str:
    return {"llama_cpp": "llama_cpp", "edge0": "edge0", "basalt": "basalt"}[module.__name__.rsplit(".", 1)[-1]]


class ImportSafetyTest(unittest.TestCase):
    """Importing the registry must not need HOME, the network or any build."""

    def test_import_and_source_dir_without_home(self):
        env = {k: v for k, v in os.environ.items() if k not in ("XDG_CACHE_HOME", "HOME")}
        env["HOME"] = "/nonexistent-home"
        done = subprocess.run(
            [sys.executable, "-c", "import local_ai.backends; print('ok')"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "ok")
        done = subprocess.run(
            [sys.executable, "-m", "local_ai.backends.basalt", "source-dir"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(os.path.join("sources", "basalt"), done.stdout)
        self.assertIn("/nonexistent-home", done.stdout)


if __name__ == "__main__":
    unittest.main()
