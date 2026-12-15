"""The llama.cpp and Basalt build commands: the upstream flows, with MAX_JOBS respected."""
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
        config = llama_build.build_config(self.tmp)
        self.assertEqual(config["configure"], list(llama_build.CONFIGURE))
        self.assertEqual(config["target"], "llama-server")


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
        config = basalt_build.build_config(self.tmp)
        self.assertEqual(config["preset"], "release")
        self.assertEqual(config["models"], "all")
        self.assertTrue(config["python_env"])
        self.assertFalse(config["peer_ada"])
        self.assertFalse(config["peer_ampere"])


if __name__ == "__main__":
    unittest.main()
