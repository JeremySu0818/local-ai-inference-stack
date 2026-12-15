"""The llama.cpp and Basalt builds: the upstream flows, the artifacts, the dependency
check, the venv self-heal, with MAX_JOBS respected."""
from __future__ import annotations

import unittest
from unittest import mock

from local_ai.backends import source
from local_ai.backends.basalt import build as basalt_build
from local_ai.backends.llama_cpp import build as llama_build
from .support import IsolatedTestCase


class LlamaBuildTest(IsolatedTestCase):
    def test_the_cuda_build_configuration_is_unchanged(self):
        recorded = []
        with mock.patch.object(source, "run", lambda cmd, *, cwd=None, what: recorded.append((what, cmd))):
            with mock.patch.dict("os.environ", {"MAX_JOBS": "6"}):
                llama_build.build_steps(self.tmp / "src", "c" * 40)
        self.assertEqual([what for what, _ in recorded], [
            "configuring llama.cpp",
            "building llama-server with 6 jobs",
        ])
        configure, build_cmd = recorded[0][1], recorded[1][1]
        self.assertEqual(configure[:4], ["cmake", "-S", str(self.tmp / "src"), "-B"])
        self.assertEqual(configure[4], str(self.tmp / "src" / "build"))
        self.assertEqual(configure[5:], ["-G", "Ninja", "-DGGML_CUDA=ON", "-DLLAMA_BUILD_UI=OFF",
                                         "-DLLAMA_USE_PREBUILT_UI=OFF", "-DCMAKE_BUILD_TYPE=Release"])
        self.assertEqual(build_cmd[:3], ["cmake", "--build", str(self.tmp / "src" / "build")])
        self.assertEqual(build_cmd[-4:], ["--target", "llama-server", "-j", "6"])

    def test_the_default_job_count_is_the_cpu_count(self):
        recorded = []
        with mock.patch.object(source, "run", lambda cmd, *, cwd=None, what: recorded.append(cmd)):
            import os
            os.environ.pop("MAX_JOBS", None)
            llama_build.build_steps(self.tmp / "src", "c" * 40)
        self.assertEqual(recorded[1][-1], str(os.cpu_count() or 1))

    def test_the_identity_is_the_build_configuration(self):
        config = llama_build.build_config()
        self.assertEqual(config["configure"], list(llama_build.CONFIGURE))
        self.assertEqual(config["target"], "llama-server")

    def test_the_artifacts_cover_the_shared_libraries_the_server_loads(self):
        # On Linux llama.cpp links the server against the libraries the build produces
        # (a RUNPATH beside the binary finds them); they are verified with the server.
        directory = self.tmp / "src"
        bindir = directory / "build" / "bin"
        bindir.mkdir(parents=True)
        (bindir / "llama-server").write_bytes(b"server")
        libraries = ("build/bin/libggml.so.1", "build/bin/libllama.so.1")
        with mock.patch.object(source, "local_shared_libraries", return_value=libraries) as ldd:
            artifacts = llama_build.build_artifacts(directory)
        self.assertEqual(artifacts, ("build/bin/llama-server",) + libraries)
        ldd.assert_called_once_with(bindir / "llama-server", directory)

    def test_a_missing_server_is_reported_as_the_missing_artifact(self):
        self.assertEqual(llama_build.build_artifacts(self.tmp), ("build/bin/llama-server",))


class BasaltBuildTest(IsolatedTestCase):
    def test_the_preset_workflow_is_used_as_upstream_defines_it(self):
        recorded = []
        with mock.patch.object(source, "run", lambda cmd, *, cwd=None, what: recorded.append((what, cmd, cwd))):
            with mock.patch.dict("os.environ", {"MAX_JOBS": "4"}):
                basalt_build.build_steps(self.tmp / "basalt", "c" * 40)
        self.assertEqual([(what, cwd) for what, _, cwd in recorded], [
            ("configuring Basalt", self.tmp / "basalt"),
            ("building Basalt (every model) with 4 jobs", self.tmp / "basalt"),
        ])
        self.assertEqual(recorded[0][1], ["cmake", "--preset", "release"])
        self.assertEqual(recorded[1][1], ["cmake", "--build", "--preset", "release", "-j", "4"])

    def test_the_identity_covers_the_preset_settings_and_upstream_defaults(self):
        config = basalt_build.build_config()
        self.assertEqual(config["preset"], "release")
        self.assertEqual(config["models"], "all")
        self.assertTrue(config["python_env"])
        self.assertFalse(config["peer_ada"])
        self.assertFalse(config["peer_ampere"])

    def test_the_dependency_check_imports_every_module(self):
        directory = self.tmp / "basalt"
        python = directory / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("x")
        good = mock.Mock(returncode=0)
        bad = mock.Mock(returncode=1)
        with mock.patch.object(basalt_build.subprocess, "run", return_value=good) as run:
            self.assertTrue(basalt_build.runtime_dependencies(directory))
        command = run.call_args[0][0]
        for module in basalt_build.PYTHON_MODULES:
            self.assertIn(module, command[-1])
        with mock.patch.object(basalt_build.subprocess, "run", return_value=bad):
            self.assertFalse(basalt_build.runtime_dependencies(directory))
        self.assertFalse(basalt_build.runtime_dependencies(self.tmp / "nowhere"))

    def test_a_broken_environment_is_dropped_before_the_build(self):
        directory = self.tmp / "basalt"
        venv = directory / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("broken")
        recorded = []
        with mock.patch.object(source, "run", lambda cmd, *, cwd=None, what: recorded.append(what)), \
             mock.patch.object(basalt_build, "runtime_dependencies", return_value=False), \
             mock.patch.dict("os.environ", {"MAX_JOBS": "4"}):
            basalt_build.build_steps(directory, "c" * 40)
        # The dependency check failed, so the directory was dropped for the upstream
        # python_env target to re-sync from the uv.lock.
        self.assertFalse(venv.exists())
        self.assertEqual(recorded, ["configuring Basalt", "building Basalt (every model) with 4 jobs"])

    def test_a_healthy_environment_is_left_for_uv_to_reuse(self):
        directory = self.tmp / "basalt"
        venv = directory / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("x")
        recorded = []
        with mock.patch.object(source, "run", lambda cmd, *, cwd=None, what: recorded.append(what)), \
             mock.patch.object(basalt_build, "runtime_dependencies", return_value=True):
            basalt_build.build_steps(directory, "c" * 40)
        self.assertTrue((venv / "bin" / "python").exists())
        self.assertEqual(len(recorded), 2)


if __name__ == "__main__":
    unittest.main()
