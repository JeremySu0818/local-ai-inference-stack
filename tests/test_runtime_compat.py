"""Runtime compatibility: the serve entry points and the command lines the engines receive."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import types
import unittest
from unittest import mock

from local_ai.backends import get_backend
from local_ai.backends import source
from local_ai.router.config import Model, load_config
from .support import IsolatedTestCase

REPO = Path(__file__).resolve().parents[1]


def fake_model(**fields) -> Model:
    base = dict(
        id="test-model",
        command=(),
        base_url="http://127.0.0.1:8000/v1",
        health_path="/health",
        endpoints=("chat/completions",),
        startup_timeout=900.0,
        stop_timeout=60.0,
        cwd=None,
    )
    base.update(fields)
    return Model(**base)


class RegistryTest(unittest.TestCase):
    def test_the_backends_are_all_registered(self):
        self.assertEqual(
            sorted(get_backend(name).name for name in ("http", "llama_cpp", "edge0", "basalt", "qwen_image")),
            ["basalt", "edge0", "http", "llama_cpp", "qwen_image"],
        )

    def test_the_shipped_model_config_still_loads(self):
        config = load_config(str(REPO / "config" / "models.yaml"))
        self.assertTrue(config.models)
        backends = {m.backend for m in config.models.values()}
        self.assertEqual(backends, {"llama_cpp", "edge0", "basalt", "qwen_image"})

    def test_llama_engine_arg_normalization_is_unchanged(self):
        from local_ai.backends.llama_cpp import normalize_engine_arg

        self.assertEqual(normalize_engine_arg("--spec_type"), "--spec-type")
        self.assertEqual(normalize_engine_arg("-ngl"), "-ngl")


class LlamaServerArgsTest(IsolatedTestCase):
    def model(self, **fields):
        defaults = dict(
            backend="llama_cpp", hf_repo="owner/repo", gguf="model.gguf", mmproj=None,
            mmproj_repo="owner/repo", draft_gguf=None, draft_repo="owner/repo",
            context_size=4096, parallel=2, ubatch_size=None, cache_type_k="q8_0",
            cache_type_v="q8_0", embedding_dimensions=(), engine_args=(),
        )
        defaults.update(fields)
        return fake_model(**defaults)

    def args(self, model):
        from local_ai.backends.llama_cpp import server

        with mock.patch.object(server, "cached_file", lambda repo, filename: f"/fake/{filename}"):
            return server.server_args(model)

    def test_the_chat_command_line_keeps_its_flags(self):
        args = self.args(self.model())
        self.assertTrue(args[0].endswith("build/bin/llama-server"))
        # The reserved sequence the backend owns comes first:
        self.assertEqual(args[1:3], ["-m", "/fake/model.gguf"])
        for flag in ("--kv-unified", "--flash-attn", "--jinja"):
            self.assertIn(flag, args)
        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "all")
        self.assertEqual(args[args.index("--fit") + 1], "off")
        self.assertEqual(args[args.index("--alias") + 1], "test-model")
        self.assertEqual(args[args.index("--ctx-size") + 1], "4096")
        self.assertEqual(args[args.index("--parallel") + 1], "2")
        self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")

    def test_draft_and_vision_files_are_passed_through(self):
        args = self.args(self.model(
            mmproj="mm.gguf", draft_gguf="draft.gguf",
            engine_args=("--spec-type", "draft-mtp", "--spec-draft-n-max", "3"),
        ))
        self.assertEqual(args[args.index("--mmproj") + 1], "/fake/mm.gguf")
        self.assertEqual(args[args.index("--spec-draft-model") + 1], "/fake/draft.gguf")
        self.assertEqual(args[-4:], ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])

    def test_ubatch_and_embeddings_variants(self):
        args = self.args(self.model(ubatch_size=128))
        self.assertEqual(args[args.index("--ubatch-size") + 1], "128")
        args = self.args(self.model(endpoints=("embeddings",), context_size=8192, parallel=1))
        self.assertIn("--embeddings", args)
        self.assertEqual(args[args.index("--batch-size") + 1], "8192")
        self.assertEqual(args[args.index("--ubatch-size") + 1], "8192")

    def test_serve_reports_a_missing_build(self):
        from local_ai.backends.llama_cpp import server

        model = self.model()
        fake_config = types.SimpleNamespace(models={"test-model": model})
        with mock.patch.object(server, "load_config", lambda path: fake_config):
            with self.assertRaises(SystemExit) as caught:
                server.serve(str(REPO / "config" / "models.yaml"), "test-model")
        self.assertIn("llama-server is missing", str(caught.exception))
        self.assertIn("setup.sh", str(caught.exception))

    def test_serve_rejects_a_foreign_model(self):
        from local_ai.backends.llama_cpp import server

        model = self.model(backend="edge0")
        fake_config = types.SimpleNamespace(models={"test-model": model})
        with mock.patch.object(server, "load_config", lambda path: fake_config):
            with self.assertRaises(SystemExit) as caught:
                server.serve(str(REPO / "config" / "models.yaml"), "test-model")
        self.assertIn("not a llama.cpp model", str(caught.exception))


class Edge0EngineArgsTest(IsolatedTestCase):
    def model(self, **fields):
        defaults = dict(
            backend="edge0", hf_repo="Edge0/Edge0-145B-NVFP4", device="cuda:0",
            context_size=262144, model_options=("du=q8", "ple-io=direct"),
            engine_args=("--vram-reserve-mib", "2048"),
        )
        defaults.update(fields)
        return fake_model(**defaults)

    def test_the_serve_command_line_keeps_its_shape(self):
        from local_ai.backends import edge0

        model = self.model()
        args = edge0.engine_args(model, "/pack", "serve")
        self.assertTrue(args[0].endswith("edge0-infer/build/cpu/bin/edge0-infer"))
        self.assertEqual(args[1:4], ["serve", "--model", "/pack"])
        self.assertEqual(args[4:6], ["--model-option", "du=q8"])
        self.assertEqual(args[args.index("--alias") + 1], "test-model")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "8000")
        self.assertEqual(args[args.index("--device") + 1], "cuda:0")
        self.assertEqual(args[args.index("--context") + 1], "262144")
        self.assertTrue(args[args.index("--strata-dir") + 1].endswith("edge0-strata"))
        self.assertTrue(args[args.index("--strata-python") + 1].endswith("edge0-strata/.venv/bin/python"))
        tail = args[args.index("--strata-arg"):]
        self.assertEqual(tail, ["--strata-arg", "--vram-reserve-mib", "--strata-arg", "2048"])

    def test_inspect_asks_for_json_and_nothing_else(self):
        from local_ai.backends import edge0

        args = edge0.engine_args(self.model(), "/pack", "inspect")
        self.assertEqual(args[:3], [str(edge0.infer()), "inspect", "--model"])
        self.assertEqual(args[4:], ["--model-option", "du=q8", "--model-option", "ple-io=direct", "--json"])

    def test_serve_reports_a_missing_build(self):
        from local_ai.backends import edge0
        from local_ai.backends.edge0 import server

        model = self.model()
        fake_config = types.SimpleNamespace(models={"test-model": model})
        with mock.patch.object(server, "load_config", lambda path: fake_config):
            with self.assertRaises(SystemExit) as caught:
                server.serve(str(REPO / "config" / "models.yaml"), "test-model")
        self.assertIn("is missing", str(caught.exception))
        self.assertIn("setup.sh", str(caught.exception))


class BasaltEngineArgsTest(IsolatedTestCase):
    def model(self, **fields):
        defaults = dict(
            backend="basalt", hf_repo="jesdga/Qwen4-35B-A3B-Basalt", pack="Qwen4-35B-A3B-NVFP4.basalt",
            context_size=1048576, parallel=4,
            model_options=("kv=int8", "vision=dynamic", "ple-io=ram"),
            engine_args=("--drafter", "mtp"),
        )
        defaults.update(fields)
        return fake_model(**defaults)

    def test_the_serve_command_line_keeps_its_shape(self):
        from local_ai.backends import basalt
        from local_ai.backends.basalt import server

        model = self.model()
        args = server.engine_args(model, "/cache/pack.basalt")
        self.assertTrue(args[0].endswith("bin/basalt"))
        self.assertEqual(args[1:3], ["serve", "/cache/pack.basalt"])
        self.assertTrue(args[args.index("--python") + 1].endswith(".venv/bin/python"))
        self.assertEqual(args[args.index("--alias") + 1], "test-model")
        self.assertEqual(args[args.index("--host") + 1], "127.0.0.1")
        self.assertEqual(args[args.index("--port") + 1], "8000")
        self.assertEqual(args[args.index("--max-context") + 1], "1048576")
        self.assertEqual(args[args.index("--max-running") + 1], "4")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--vision") + 1], "dynamic")
        self.assertEqual(args[args.index("--ple-io") + 1], "ram")
        self.assertEqual(args[-2:], ["--drafter", "mtp"])

    def test_serve_reports_a_missing_build(self):
        from local_ai.backends.basalt import server

        model = self.model()
        fake_config = types.SimpleNamespace(models={"test-model": model})
        with mock.patch.object(server, "load_config", lambda path: fake_config):
            with self.assertRaises(SystemExit) as caught:
                server.serve(str(REPO / "config" / "models.yaml"), "test-model")
        self.assertIn("Basalt bin/basalt is missing", str(caught.exception))


class CliTest(IsolatedTestCase):
    def run_module(self, engine, *args):
        env = dict(os.environ)
        return subprocess.run(
            [sys.executable, "-m", f"local_ai.backends.{engine}", *args],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

    def test_source_dir_names_the_managed_directory(self):
        done = self.run_module("llama_cpp", "source-dir")
        self.assertEqual(done.returncode, 0, done.stderr)
        values = {"llama_cpp": source.revision_of("llama_cpp")}
        self.assertEqual(
            Path(done.stdout.strip()),
            source.managed_dir("llama_cpp", values["llama_cpp"]),
        )

    def test_a_bad_invocation_prints_the_usage(self):
        done = self.run_module("edge0", "nonsense")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("Usage:", done.stderr)


if __name__ == "__main__":
    unittest.main()
