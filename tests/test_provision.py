"""The build lifecycle: trusted-build reuse, identity isolation, corruption recovery,
atomic publishing, locking, interruption, switching and rollback."""
from __future__ import annotations

import contextlib
import io
from pathlib import Path
import shutil
import threading
import unittest
from unittest import mock

from local_ai.backends import base, source
from .support import FakeUpstream, IsolatedTestCase

ENGINE = "test_engine"
ARTIFACT = "artifact.bin"
MARKER = "dependency-ok"  # the stand-in for what the verify hook checks


class Harness:
    """A stand-in engine whose build steps are observable and can fail on demand."""

    def __init__(self, upstream: FakeUpstream):
        self.upstream = upstream
        self.calls: list[str] = []
        self.flag = "one"
        self.fail_steps = False
        self.verify_ok = True

    def config(self) -> dict:
        return {"flag": self.flag}

    def steps(self, directory: Path, commit: str) -> None:
        self.calls.append(commit)
        tracked = directory / "file.txt"
        if tracked.is_file():
            # Simulate a local patch: it must apply to a pristine tree every build,
            # and file.txt is the tree's only legitimate drift (dirty_allowed).
            tracked.write_text(tracked.read_text() + "patched\n")
        (directory / ARTIFACT).write_bytes(b"payload")
        (directory / MARKER).write_text("ok")
        if self.fail_steps:
            raise source.SourceError("build interrupted")

    def verify(self, directory: Path) -> bool:
        return self.verify_ok and (directory / MARKER).is_file()

    def provision(self, revision: str | None = None) -> None:
        with contextlib.redirect_stdout(io.StringIO()):  # the build log is setup's output, not the test's
            source.provision(
                ENGINE,
                tools={},
                config=self.config,
                steps=self.steps,
                artifacts=lambda _directory: (ARTIFACT,),
                revision=revision,
                verify=self.verify,
                dirty_allowed=("file.txt",),
            )

    def build_dir(self, revision: str = "v1", flag: str | None = None) -> Path:
        """Where provision puts this harness's build, computed the way it computes it."""
        _revision, commit = source.resolve_pins(ENGINE, revision)
        key = source.digest({
            "engine": ENGINE,
            "commit": commit,
            "config": source.digest({"flag": self.flag if flag is None else flag}),
            "toolchain": source.toolchain_key(),
        })
        return source.revision_dir(ENGINE, revision) / "builds" / key


class ProvisionTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.upstream.commit()  # file.txt at revision 1; the tag sits one commit later
        self.first = self.upstream.commit(name="other.txt")
        self.upstream.tag("v1", self.first)
        self.harness = Harness(self.upstream)
        # The pin as versions.env locks it: a tag and the commit it was locked to,
        # resolved offline.  test_engine joins the engine registries for the test.
        self.patch_pin("v1", self.first)

    def patch_pin(self, revision: str, commit: str) -> None:
        for patcher in (
            mock.patch.dict(source.REVISION_KEYS, {"test_engine": "TEST_REVISION"}),
            mock.patch.dict(source.COMMIT_KEYS, {"test_engine": "TEST_COMMIT"}),
            mock.patch.object(
                base, "backend_versions", return_value={"TEST_REVISION": revision, "TEST_COMMIT": commit}
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    @property
    def rev_dir(self) -> Path:
        return source.revision_dir(ENGINE, "v1")

    def published(self):
        return source.read_published(self.rev_dir)

    def test_first_build_checks_out_detached_publishes_and_stamps(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        self.assertEqual(self.harness.calls, [self.first])
        self.assertEqual(source.git_head(directory), self.first)
        self.assertTrue((directory / ".git").is_dir())
        state = source.read_state(directory)
        self.assertEqual(state["revision"], "v1")
        self.assertEqual(state["commit"], self.first)
        self.assertEqual(state["config"], source.digest({"flag": "one"}))
        self.assertEqual(
            state["artifacts"][ARTIFACT]["sha256"],
            source.sha256_file(directory / ARTIFACT),
        )
        self.assertEqual((directory / "file.txt").read_text().count("patched"), 1)
        # The published pointer names the verified build, and the runtime follows it.
        pointer = self.published()
        self.assertEqual(pointer["key"], directory.name)
        self.assertEqual(pointer["commit"], self.first)
        self.assertEqual(source.runtime_dir(ENGINE), directory)

    def test_a_second_run_reuses_the_trusted_build(self):
        self.harness.provision()
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 1)
        directory = self.harness.build_dir()
        # The simulated patch is legitimate drift and stays applied.
        self.assertEqual((directory / "file.txt").read_text().count("patched"), 1)
        self.assertEqual(source.modified_tracked(directory), {"file.txt"})
        self.assertTrue(source.tree_matches(directory, self.first, ("file.txt",)))
        self.assertFalse(source.tree_matches(directory, self.first, ()))

    def test_a_config_change_isolates_a_new_build_and_keeps_the_old(self):
        self.harness.provision()
        old = self.harness.build_dir()
        self.harness.flag = "two"
        self.harness.provision()
        new = self.harness.build_dir()
        self.assertNotEqual(old, new)
        self.assertEqual(len(self.harness.calls), 2)
        # Settings that produce different artifacts never share a directory, and the
        # runtime only ever serves the build the pointer names.
        self.assertEqual(self.published()["key"], new.name)
        self.assertEqual(source.runtime_dir(ENGINE), new)
        self.assertTrue((old / source.STATE_FILE).is_file())

    def test_rollback_republishes_a_previous_build_without_rebuilding(self):
        self.harness.provision()
        old = self.harness.build_dir()
        self.harness.flag = "two"
        self.harness.provision()
        calls_before = len(self.harness.calls)
        self.harness.flag = "one"
        self.harness.provision()
        # The earlier key is trusted again: its stamp and artifacts were kept, so the
        # rollback is republishing the pointer, not recompiling.
        self.assertEqual(len(self.harness.calls), calls_before)
        self.assertEqual(self.published()["key"], old.name)
        self.assertEqual(source.runtime_dir(ENGINE), old)

    def test_a_corrupted_artifact_is_rebuilt_from_source(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        (directory / ARTIFACT).write_bytes(b"corrupted")
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        # Fresh bytes from a from-source rebuild — never the corrupt ones re-hashed.
        self.assertEqual((directory / ARTIFACT).read_bytes(), b"payload")
        self.assertEqual(self.published()["key"], directory.name)

    def test_a_corrupted_artifact_with_a_failing_build_withdraws_the_pointer(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        (directory / ARTIFACT).write_bytes(b"corrupted")
        self.harness.fail_steps = True
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(source.SourceError):
            self.harness.provision()
        # The pointer is withdrawn and nothing new is certified: the corrupt build is
        # gone (the rebuild started over from a fresh checkout) and the runtime fails
        # loudly on its own path instead of serving bytes no build vouched for.
        self.assertIsNone(self.published())
        self.assertIsNone(source.read_state(directory))
        self.assertEqual(source.runtime_dir(ENGINE), self.rev_dir)
        self.assertIn("withdrew", stderr.getvalue())

    def test_a_deleted_artifact_rebuilds(self):
        self.harness.provision()
        (self.harness.build_dir() / ARTIFACT).unlink()
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        self.assertIsNotNone(self.published())

    def test_an_invalid_manifest_discards_and_rebuilds(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        sentinel = directory / "keep-me"
        sentinel.write_text("untracked")
        (directory / source.STATE_FILE).write_text("{not json")
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        # A manifest that certifies nothing takes its directory with it: the rebuild
        # starts from a fresh checkout, sentinel and all.
        self.assertFalse(sentinel.exists())
        self.assertIsNotNone(source.read_state(directory))
        self.assertEqual(self.published()["key"], directory.name)

    def test_a_foreign_manifest_discards_and_rebuilds(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        sentinel = directory / "keep-me"
        sentinel.write_text("untracked")
        source.write_state(directory, dict(source.read_state(directory), commit="f" * 40))
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        self.assertFalse(sentinel.exists())
        self.assertEqual(source.read_state(directory)["commit"], self.first)
        self.assertEqual(source.git_head(directory), self.first)

    def test_a_tampered_tree_resets_and_repairs_in_place(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        sentinel = directory / "keep-me"
        sentinel.write_text("untracked")
        (directory / "other.txt").write_text("tampered\n")  # tracked, not legitimate drift
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        # Incremental: the directory and its untracked files survive, the tracked tree
        # is reset to the commit, and the patch applies exactly once more.
        self.assertTrue(sentinel.exists())
        self.assertEqual((directory / "other.txt").read_text(), "revision 2\n")
        self.assertEqual((directory / "file.txt").read_text().count("patched"), 1)

    def test_a_failed_rebuild_of_another_key_leaves_the_published_build(self):
        self.harness.provision()
        first_build = self.harness.build_dir()
        self.harness.flag = "two"
        self.harness.fail_steps = True
        with self.assertRaises(source.SourceError):
            self.harness.provision()
        # The failed rebuild touched only its own directory: the published build, its
        # pointer and the runtime path are exactly as the last good run left them.
        self.assertTrue((first_build / source.STATE_FILE).is_file())
        self.assertEqual(self.published()["key"], first_build.name)
        self.assertEqual(source.runtime_dir(ENGINE), first_build)
        self.assertIsNone(source.read_state(self.harness.build_dir()))

    def test_a_broken_dependency_check_repairs_incrementally(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        sentinel = directory / "keep-me"
        sentinel.write_text("untracked")
        (directory / MARKER).unlink()  # the environment broke after a good build
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        # Artifacts and tree are sound: the directory is repaired in place, not
        # discarded, and the pointer comes back once the check passes again.
        self.assertTrue(sentinel.exists())
        self.assertTrue((directory / MARKER).is_file())
        self.assertEqual(self.published()["key"], directory.name)

    def test_a_dependency_check_failure_after_a_fresh_build_fails_the_build(self):
        self.harness.verify_ok = False
        with self.assertRaises(source.SourceError) as caught:
            self.harness.provision()
        self.assertIn("dependency check", str(caught.exception))
        directory = self.harness.build_dir()
        self.assertIsNone(source.read_state(directory))  # nothing stamped unverified
        self.assertIsNone(self.published())
        # With the check passing, the unverified directory is discarded and rebuilt.
        self.harness.verify_ok = True
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        self.assertIsNotNone(source.read_state(directory))
        self.assertEqual(self.published()["key"], directory.name)

    def test_an_interrupted_build_leaves_no_state_and_recovers(self):
        self.harness.fail_steps = True
        with self.assertRaises(source.SourceError):
            self.harness.provision()
        self.assertIsNone(source.read_state(self.harness.build_dir()))
        self.assertIsNone(self.published())
        self.harness.fail_steps = False
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), 2)
        self.assertIsNotNone(source.read_state(self.harness.build_dir()))
        # The patch applied once on the failed run was reset before the rebuild applied it once.
        self.assertEqual((self.harness.build_dir() / "file.txt").read_text().count("patched"), 1)

    def test_a_moved_tag_keeps_the_locked_commit_and_says_so(self):
        self.harness.provision()
        second = self.upstream.commit()
        self.upstream.tag("v1", second, move=True)
        shutil.rmtree(self.rev_dir)  # a cache clear: no clone holds the objects yet
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.harness.provision()
        # The recorded commit resolved offline; the fresh clone fetched its history
        # and the build sits at it, while setup reports where the tag went.
        self.assertEqual(self.harness.calls, [self.first, self.first])
        directory = self.harness.build_dir()
        self.assertEqual(source.git_head(directory), self.first)
        self.assertEqual(source.read_state(directory)["commit"], self.first)
        self.assertIn("locked commit stays", stderr.getvalue())
        self.assertIn("versions.env", stderr.getvalue())

    def test_a_recorded_commit_resolves_without_touching_the_network(self):
        with mock.patch.object(source, "resolve_tag_commit", side_effect=AssertionError("network")):
            self.assertEqual(source.resolve_pins(ENGINE), ("v1", self.first))

    def test_an_unrecorded_tag_resolves_and_says_how_to_lock_it(self):
        with mock.patch.object(base, "backend_versions", return_value={"TEST_REVISION": "v1"}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                pair = source.resolve_pins(ENGINE)
        self.assertEqual(pair, ("v1", self.first))
        self.assertIn(f"TEST_COMMIT={self.first}", stderr.getvalue())
        self.assertIn("versions.env", stderr.getvalue())

    def test_an_offline_reuse_run_needs_no_upstream(self):
        self.harness.provision()
        directory = self.harness.build_dir()
        # The upstream disappears: a trusted build still reuses, pointer included.
        with mock.patch.dict(source.REPOSITORIES, {ENGINE: "file:///nonexistent"}):
            self.harness.provision()
        self.assertEqual(len(self.harness.calls), 1)
        self.assertEqual(self.published()["key"], directory.name)

    def test_a_full_hash_pin_builds_at_that_commit(self):
        second = self.upstream.commit()
        self.harness.provision(second)
        directory = self.harness.build_dir(revision=second)
        self.assertEqual(source.git_head(directory), second)
        self.assertEqual(source.read_state(directory)["commit"], second)

    def test_moving_the_pin_to_a_new_commit_is_how_upgrades_happen(self):
        self.harness.provision()
        second = self.upstream.commit()
        self.harness.provision(second)
        self.assertEqual(self.harness.calls, [self.first, second])
        # The old build survives: rollback is switching the pin back, and the trusted
        # build republishes without recompiling.
        old = self.harness.build_dir()
        self.assertTrue((old / source.STATE_FILE).is_file())
        calls_before = len(self.harness.calls)
        self.harness.provision()
        self.assertEqual(len(self.harness.calls), calls_before)
        self.assertEqual(source.runtime_dir(ENGINE), old)

    def test_an_unknown_tag_is_a_pin_error_and_stamps_nothing(self):
        with mock.patch.object(base, "backend_versions", return_value={"TEST_REVISION": "v9.9.9"}):
            with self.assertRaises(source.SourceError) as caught:
                self.harness.provision()
        self.assertIn("v9.9.9", str(caught.exception))
        self.assertIn("versions.env", str(caught.exception))
        self.assertEqual(self.harness.calls, [])

    def test_parallel_setups_of_one_engine_serialize(self):
        self.harness.provision()  # build once so the second run only verifies

        started = threading.Event()
        done = threading.Event()

        def second_run():
            started.set()
            self.harness.provision()
            done.set()

        with source.build_lock(ENGINE, "v1"):
            thread = threading.Thread(target=second_run)
            thread.start()
            started.wait(5)
            self.assertFalse(done.wait(0.5), "the second setup must wait for the lock")
        thread.join(10)
        self.assertTrue(done.is_set())


class LockAndToolTest(IsolatedTestCase):
    def test_the_lock_releases_when_the_builder_goes_away(self):
        with source.build_lock(ENGINE, "v0"):
            pass
        # A fresh acquisition works right after: an interrupted builder's lock died with it.
        with source.build_lock(ENGINE, "v0"):
            pass

    def test_missing_tools_are_reported_by_name(self):
        with self.assertRaises(source.ToolError) as caught:
            source.require_tools({"local-ai-no-such-tool": "Install it and retry."})
        self.assertIn("local-ai-no-such-tool", str(caught.exception))
        source.require_tools({"sh": "unused"})

    def test_max_jobs(self):
        import os

        saved = os.environ.get("MAX_JOBS")
        self.addCleanup(
            lambda: os.environ.__setitem__("MAX_JOBS", saved)
            if saved is not None
            else os.environ.pop("MAX_JOBS", None)
        )
        os.environ["MAX_JOBS"] = "8"
        self.assertEqual(source.build_jobs(), 8)
        os.environ["MAX_JOBS"] = "0"
        with self.assertRaises(source.SourceError):
            source.build_jobs()
        os.environ["MAX_JOBS"] = "many"
        with self.assertRaises(source.SourceError):
            source.build_jobs()
        os.environ.pop("MAX_JOBS")
        self.assertEqual(source.build_jobs(), os.cpu_count() or 1)

    def test_run_cli_exit_codes(self):
        source.run_cli(lambda: None)

        def fail_with(error):
            def action():
                raise error
            return action

        with self.assertRaises(SystemExit) as caught:
            source.run_cli(fail_with(source.ToolError("missing")))
        self.assertEqual(caught.exception.code, 127)
        with self.assertRaises(SystemExit) as caught:
            source.run_cli(fail_with(source.SourceError("broken")))
        self.assertEqual(caught.exception.code, 1)

    def test_run_reports_the_command_on_failure(self):
        with self.assertRaises(source.SourceError) as caught:
            source.run(["false"], what="a command that fails")
        self.assertIn("a command that fails", str(caught.exception))
        self.assertIn("false", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
