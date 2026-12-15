"""The Edge0 build: patch application and drift, template patching, ggml compatibility,
GPU-architecture identity, the dependency check, the venv self-heal and the commands."""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest
from unittest import mock

from local_ai.backends import source
from local_ai.backends.edge0 import build
from .support import IsolatedTestCase, git

REPO = Path(__file__).resolve().parents[1]
PATCHES = REPO / "src" / "local_ai/backends/edge0/patches"
GGML_PIN = "a" * 40


def patch_preimage(patch_path: Path) -> dict[str, str]:
    """Rebuild the pre-image of every file a git patch touches (one contiguous hunk each)."""
    files: dict[str, list[str]] = {}
    hunks: dict[str, int] = {}
    current = None
    for line in patch_path.read_text().splitlines():
        if line.startswith("diff --git "):
            current = line.split(" b/", 1)[1]
            files[current] = []
            hunks[current] = 0
        elif line.startswith("@@"):
            hunks[current] += 1
        elif current is not None and hunks[current] and line[:1] in (" ", "-"):
            files[current].append(line[1:])
    assert all(count == 1 for count in hunks.values()), "fixture support expects one hunk per file"
    assert all(files.values()), "empty pre-image"
    return {name: "\n".join(lines) + "\n" for name, lines in files.items()}


class Edge0Tree(IsolatedTestCase):
    """A miniature Edge0 checkout: the patched sources, templates, ggml note, requirements."""

    def setUp(self):
        super().setUp()
        self.tree = self.tmp / "edge0"
        self.tree.mkdir()
        git(self.tree, "init", "-q", ".")
        git(self.tree, "config", "user.name", "fixture")
        git(self.tree, "config", "user.email", "fixture@invalid")
        preimage = patch_preimage(PATCHES / "router-access-log.patch")
        for name, content in preimage.items():
            path = self.tree / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        models = self.tree / "edge0-strata" / "edge0" / "models"
        models.mkdir(parents=True)
        for name in ("edge0-145b.json", "edge0-120b.json"):
            (models / name).write_text(json.dumps({
                "exe": "${STRATA_DIR}/build/strata${EXE_SUFFIX}",
                "args": ["--pack", "${MODEL_DIR}", "--kv", "int8"],
                "cwd": "${STRATA_DIR}",
            }, indent=2) + "\n")
        ggml_note = self.tree / "edge0-strata" / "third_party" / "ggml"
        ggml_note.mkdir(parents=True)
        (ggml_note / "VERSION.txt").write_text(f"{GGML_PIN} Mon Sep 20 2026 +0800\n")
        (self.tree / "edge0-strata" / "requirements.txt").write_text("numpy==1\n")
        git(self.tree, "add", "-A")
        git(self.tree, "commit", "-qm", "fixture")

    def read(self, relative: str) -> str:
        return (self.tree / relative).read_text()


class PatchTest(Edge0Tree):
    def test_the_patch_applies_and_removes_the_record_logging(self):
        build.apply_patches(self.tree)
        serve = self.read("edge0-infer/tools/cli/serve.cpp")
        proxy = self.read("edge0-infer/tools/cli/serve_delegate_proxy.cpp")
        self.assertNotIn("history.add(record)", serve)
        self.assertNotIn("record_json(record).dump()", serve)
        self.assertIn("state->recorded = true;", serve)
        self.assertNotIn("history.add(record)", proxy)
        self.assertNotIn("record_json(record).dump()", proxy)
        self.assertIn("(void)record;", proxy)

    def test_upstream_drift_fails_loudly_instead_of_skipping(self):
        serve = self.tree / "edge0-infer/tools/cli/serve.cpp"
        serve.write_text(self.read("edge0-infer/tools/cli/serve.cpp").replace(
            "if (state->recorded) return;", "if (state->recorded) return; // upstream changed this"
        ))
        git(self.tree, "add", "-A")
        git(self.tree, "commit", "-qm", "drift")
        with self.assertRaises(source.SourceError) as caught:
            build.apply_patches(self.tree)
        message = str(caught.exception)
        self.assertIn("router-access-log.patch", message)
        self.assertIn("does not apply", message)

    def test_the_patched_files_are_the_trees_only_legitimate_drift(self):
        build.apply_patches(self.tree)
        build.patch_templates(self.tree)
        drifted = source.modified_tracked(self.tree)
        self.assertEqual(drifted, set(build.DIRTY_ALLOWED))
        self.assertTrue(source.tree_matches(self.tree, git(self.tree, "rev-parse", "HEAD"), build.DIRTY_ALLOWED))


class TemplatePatchTest(Edge0Tree):
    def test_the_vision_section_is_written_once_and_stably(self):
        build.patch_templates(self.tree)
        first = {n: self.read(f"edge0-strata/edge0/models/{n}") for n in ("edge0-145b.json", "edge0-120b.json")}
        build.patch_templates(self.tree)
        second = {n: self.read(f"edge0-strata/edge0/models/{n}") for n in ("edge0-145b.json", "edge0-120b.json")}
        self.assertEqual(first, second)
        for name, text in first.items():
            config = json.loads(text)
            self.assertEqual(config["args"].count("--vision"), 1)
            self.assertEqual(config["args"][-1], "--vision")
            vision = config["vision"]
            self.assertEqual(vision["exe"], "${STRATA_DIR}/build-vision/bin/strata-vision")
            self.assertEqual(vision["mmproj"], "${MODEL_DIR}/mmproj-BF16.gguf")
            self.assertEqual(vision["model"], "${MODEL_DIR}/model-skeleton.gguf")
            self.assertIs(vision["gpu"], False)
            self.assertEqual(vision["max_tokens"], 1024)

    def test_threads_follow_the_machine(self):
        with mock.patch("os.cpu_count", return_value=24):
            self.assertEqual(build._vision_threads(), 12)
        with mock.patch("os.cpu_count", return_value=4):
            self.assertEqual(build._vision_threads(), 2)
        with mock.patch("os.cpu_count", return_value=64):
            self.assertEqual(build._vision_threads(), 16)


class GgmlCompatibilityTest(Edge0Tree):
    def test_the_upstream_pin_is_the_required_revision(self):
        with mock.patch.object(source, "resolve_pins", return_value=(GGML_PIN, GGML_PIN)):
            self.assertEqual(build.check_ggml_compatibility(self.tree), GGML_PIN)

    def test_a_mismatched_pin_is_refused(self):
        with mock.patch.object(source, "resolve_pins", return_value=("b" * 40, "b" * 40)):
            with self.assertRaises(source.SourceError) as caught:
                build.check_ggml_compatibility(self.tree)
            message = str(caught.exception)
            self.assertIn("b" * 40, message)
            self.assertIn(GGML_PIN, message)
            self.assertIn("VERSION.txt", message)

    def test_a_missing_version_file_is_reported(self):
        (self.tree / "edge0-strata" / "third_party" / "ggml" / "VERSION.txt").unlink()
        with self.assertRaises(source.SourceError) as caught:
            build.check_ggml_compatibility(self.tree)
        self.assertIn("incomplete", str(caught.exception))


class GpuArchitecturesTest(Edge0Tree):
    def test_an_explicit_setting_wins(self):
        with mock.patch.dict("os.environ", {"STRATA_CUDA_ARCHITECTURES": "89,90"}):
            self.assertEqual(build._gpu_architectures(), "89,90")

    def test_native_resolves_to_the_machines_gpus(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_CUDA_ARCHITECTURES"}
        with mock.patch.dict("os.environ", env, clear=True):
            with mock.patch.object(build, "_compute_capabilities", return_value=["89", "120"]):
                self.assertEqual(build._gpu_architectures(), "89,120")

    def test_native_means_the_literal_without_nvidia_smi(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_CUDA_ARCHITECTURES"}
        with mock.patch.dict("os.environ", env, clear=True):
            with mock.patch.object(build, "_compute_capabilities", return_value=[]):
                self.assertEqual(build._gpu_architectures(), "native")

    def test_the_query_normalizes_compute_capabilities(self):
        good = mock.Mock(returncode=0, stdout="12.0\n12.0\nnot-a-cap\n")
        with mock.patch.object(build.subprocess, "run", return_value=good):
            self.assertEqual(build._compute_capabilities(), ["120"])
        failed = mock.Mock(returncode=1, stdout="")
        with mock.patch.object(build.subprocess, "run", return_value=failed):
            self.assertEqual(build._compute_capabilities(), [])


class RuntimeDependenciesTest(Edge0Tree):
    def test_a_missing_environment_fails_the_check(self):
        self.assertFalse(build.runtime_dependencies(self.tree))

    def test_the_check_imports_every_module_and_reads_the_result(self):
        python = self.tree / "edge0-strata" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("x")
        good = mock.Mock(returncode=0)
        bad = mock.Mock(returncode=1)
        with mock.patch.object(build.subprocess, "run", return_value=good) as run:
            self.assertTrue(build.runtime_dependencies(self.tree))
        command = run.call_args[0][0]
        for module in build.PYTHON_MODULES:
            self.assertIn(module, command[-1])
        with mock.patch.object(build.subprocess, "run", return_value=bad):
            self.assertFalse(build.runtime_dependencies(self.tree))

    def test_an_unreadable_interpreter_fails_the_check(self):
        python = self.tree / "edge0-strata" / ".venv" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("not an interpreter\n")  # not executable
        self.assertFalse(build.runtime_dependencies(self.tree))


class BuildConfigTest(Edge0Tree):
    def config(self, architectures: str = "120") -> dict:
        with mock.patch.object(source, "resolve_pins", return_value=(GGML_PIN, GGML_PIN)):
            return build.build_config(architectures)

    def test_the_identity_covers_dependency_settings_and_patches(self):
        config = self.config()
        self.assertEqual(config["ggml_commit"], GGML_PIN)
        self.assertEqual(config["strata"]["architectures"], "120")
        self.assertEqual(config["infer"], {"preset": "cpu", "target": "edge0-infer"})
        self.assertEqual(config["patches"], {
            name: source.sha256_file(path) for name, path in
            ((p.name, p) for p in sorted(PATCHES.glob("*.patch")))
        })
        self.assertEqual(config["engine_python"], {"python": "3.12"})
        self.assertEqual(config["templates"]["threads"], build._vision_threads())
        self.assertRegex(config["templates"]["step"], r"^[0-9a-f]{64}$")

    def test_the_requirements_file_needs_no_hash_of_its_own(self):
        # The pinned Edge0 commit fixes the requirements file's content; hashing it
        # against a checkout would also make the identity depend on reading one.
        before = source.digest(self.config())
        (self.tree / "edge0-strata" / "requirements.txt").write_text("numpy==2\n")
        self.assertEqual(source.digest(self.config()), before)

    def test_changing_the_dependency_or_the_architectures_changes_the_identity(self):
        before = source.digest(self.config())
        self.assertNotEqual(source.digest(self.config("90")), before)
        with mock.patch.object(source, "resolve_pins", return_value=("c" * 40, "c" * 40)):
            self.assertNotEqual(source.digest(build.build_config("120")), before)


class BuildStepsTest(Edge0Tree):
    def steps(self, **overrides):
        """Run build_steps against the fixture tree with the build tools mocked out."""
        recorded = []

        def fake_run(cmd, *, cwd=None, what):
            recorded.append((what, cmd, cwd))

        markers = []
        real_apply, real_templates = build.apply_patches, build.patch_templates

        def record_apply(directory):
            markers.append("patches")
            real_apply(directory)

        def record_templates(directory):
            markers.append("templates")
            real_templates(directory)

        patches = {
            "run": mock.patch.object(source, "run", fake_run),
            "ensure_repo": mock.patch.object(source, "ensure_repo"),
            "prepare_tree": mock.patch.object(source, "prepare_tree"),
            "resolve_pins": mock.patch.object(source, "resolve_pins", return_value=(GGML_PIN, GGML_PIN)),
            "apply": mock.patch.object(build, "apply_patches", side_effect=record_apply),
            "templates": mock.patch.object(build, "patch_templates", side_effect=record_templates),
            "nvcc": mock.patch.object(build.shutil, "which", return_value="/opt/cuda/bin/nvcc"),
            "env": mock.patch.dict("os.environ", {"MAX_JOBS": "5"}),
        }
        patches.update(overrides)
        mocks = {}
        for name, patcher in patches.items():
            mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)
        build.build_steps(self.tree, "c" * 40, "120")
        return recorded, markers, mocks

    def test_the_commands_follow_the_upstream_build_flows(self):
        recorded, markers, _ = self.steps()
        ggml = self.tree / "edge0-strata" / "third_party" / "llama.cpp"
        strata = self.tree / "edge0-strata"
        infers = self.tree / "edge0-infer"
        whats = [what for what, _, _ in recorded]
        self.assertEqual(whats, [
            "configuring edge0-strata",
            "building edge0-strata with 5 jobs",
            "creating the engine environment",
            "installing the engine requirements",
            "configuring strata-vision",
            "building strata-vision with 5 jobs",
            "configuring edge0-infer",
            "building edge0-infer with 5 jobs",
        ])
        cmds = {what: cmd for what, cmd, _ in recorded}
        self.assertEqual(cmds["configuring edge0-strata"][:2], ["cmake", "-S"])
        for flag in ("-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc",
                     "-DCMAKE_CUDA_ARCHITECTURES=120", "-DSTRATA_ENABLE_CUDA=ON", f"-DSTRATA_GGML_DIR={ggml}"):
            self.assertIn(flag, cmds["configuring edge0-strata"])
        self.assertEqual(cmds["building edge0-strata with 5 jobs"][-4:], ["--target", "strata", "-j", "5"])
        self.assertEqual(cmds["creating the engine environment"][:4], ["uv", "venv", "--python", "3.12"])
        self.assertIn(str(strata / "requirements.txt"), cmds["installing the engine requirements"])
        for flag in ("-DLLAMA_DIR=" + str(ggml), "-DSTRATA_VISION_CUDA=OFF", "-DSTRATA_PORTABLE=OFF"):
            self.assertIn(flag, cmds["configuring strata-vision"])
        self.assertEqual(cmds["building strata-vision with 5 jobs"][-4:], ["--target", "strata-vision", "-j", "5"])
        self.assertEqual(cmds["configuring edge0-infer"], ["cmake", "--preset", "cpu"])
        self.assertEqual(cmds["building edge0-infer with 5 jobs"],
                         ["cmake", "--build", "--preset", "cpu", "--target", "edge0-infer", "-j", "5"])
        cwd = {what: c for what, _, c in recorded}
        self.assertEqual(cwd["configuring edge0-infer"], infers)
        self.assertEqual(cwd["building edge0-infer with 5 jobs"], infers)
        self.assertTrue(all(cwd[what] is None for what in whats[:6]))
        # The real patch and template steps ran against the tree, in build order.
        self.assertEqual(markers, ["patches", "templates"])
        self.assertIn("(void)record;", self.read("edge0-infer/tools/cli/serve_delegate_proxy.cpp"))
        self.assertIn("--vision", json.loads(self.read("edge0-strata/edge0/models/edge0-145b.json"))["args"])

    def test_a_broken_environment_is_dropped_before_the_build(self):
        venv = self.tree / "edge0-strata" / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("not an interpreter\n")
        recorded, _, _ = self.steps()
        # The fake interpreter fails the dependency check, so the directory was dropped
        # for uv to rebuild from the pinned requirements.
        self.assertFalse(venv.exists())
        self.assertIn("creating the engine environment", [what for what, _, _ in recorded])

    def test_a_healthy_environment_is_left_for_uv_to_reuse(self):
        venv = self.tree / "edge0-strata" / ".venv"
        (venv / "bin").mkdir(parents=True)
        (venv / "bin" / "python").write_text("x")
        with mock.patch.object(build, "runtime_dependencies", return_value=True):
            recorded, _, _ = self.steps()
        self.assertTrue((venv / "bin" / "python").exists())  # untouched: uv re-syncs in place
        self.assertIn("creating the engine environment", [what for what, _, _ in recorded])

    def test_the_ggml_checkout_is_prepared_at_the_pinned_commit(self):
        _, _, mocks = self.steps()
        ggml = self.tree / "edge0-strata" / "third_party" / "llama.cpp"
        mocks["ensure_repo"].assert_called_once_with(ggml, "edge0_ggml", GGML_PIN)
        mocks["prepare_tree"].assert_called_once_with(ggml, GGML_PIN)


class EnsureWiringTest(IsolatedTestCase):
    def test_every_engine_builds_through_the_shared_lifecycle(self):
        from local_ai.backends.basalt import build as basalt_build
        from local_ai.backends.edge0 import build as edge0_build
        from local_ai.backends.llama_cpp import build as llama_build

        captured = {}

        def fake_provision(engine, **kwargs):
            captured[engine] = kwargs

        with mock.patch.object(source, "provision", fake_provision):
            with mock.patch.object(edge0_build, "_gpu_architectures", return_value="120"):
                llama_build.ensure()
                edge0_build.ensure()
                basalt_build.ensure()

        self.assertEqual(set(captured), {"llama_cpp", "edge0", "basalt"})
        self.assertEqual(set(captured["llama_cpp"]), {"tools", "config", "steps", "artifacts"})
        self.assertEqual(
            set(captured["edge0"]), {"tools", "config", "steps", "artifacts", "verify", "dirty_allowed"}
        )
        self.assertEqual(set(captured["basalt"]), {"tools", "config", "steps", "artifacts", "verify"})
        self.assertIs(captured["edge0"]["verify"], edge0_build.runtime_dependencies)
        self.assertIs(captured["basalt"]["verify"], basalt_build.runtime_dependencies)
        self.assertEqual(captured["edge0"]["dirty_allowed"], edge0_build.DIRTY_ALLOWED)

        # The artifacts are callable and name the engine's programs.
        self.assertEqual(captured["llama_cpp"]["artifacts"](self.tmp), ("build/bin/llama-server",))
        self.assertEqual(captured["edge0"]["artifacts"](self.tmp), (
            "edge0-infer/build/cpu/bin/edge0-infer",
            "edge0-strata/build/strata",
            "edge0-strata/.venv/bin/python",
            "edge0-strata/build-vision/bin/strata-vision",
        ))
        self.assertEqual(captured["basalt"]["artifacts"](self.tmp), (
            "bin/basalt", "bin/basalt-bench", "bin/basalt-vision", ".venv/bin/python",
        ))

        # Edge0's config and steps see the one architecture resolved for this run.
        with mock.patch.object(source, "resolve_pins", return_value=(GGML_PIN, GGML_PIN)):
            config = captured["edge0"]["config"]()
        self.assertEqual(config["strata"]["architectures"], "120")


if __name__ == "__main__":
    unittest.main()
