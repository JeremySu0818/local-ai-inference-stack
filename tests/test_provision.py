"""The build lifecycle: fast path, rebuild triggers, locking, interruption, switching, rollback."""
from __future__ import annotations

import contextlib
import io
import threading
import unittest

from local_ai.backends import source
from .support import FakeUpstream, IsolatedTestCase

ENGINE = "test_engine"
ARTIFACT = "artifact.bin"


class Harness:
    """A stand-in engine whose build steps are observable and can fail on demand."""

    def __init__(self, upstream: FakeUpstream, tmp):
        self.upstream = upstream
        self.tmp = tmp
        self.calls: list[str] = []
        self.flag = "one"
        self.fail_after_patch = False
        self.patch_count = 0

    def config(self, _directory):
        return {"flag": self.flag}

    def steps(self, directory, commit):
        self.calls.append(commit)
        tracked = directory / "file.txt"
        if tracked.is_file():
            # Simulate a local patch: it must apply to a pristine tree every build.
            self.patch_count += 1
            tracked.write_text(tracked.read_text() + "patched\n")
        (directory / ARTIFACT).write_bytes(b"payload")
        if self.fail_after_patch:
            raise source.SourceError("build interrupted")

    def provision(self, revision):
        source.provision(
            ENGINE,
            tools={},
            config=self.config,
            steps=self.steps,
            artifacts=(ARTIFACT,),
            revision=revision,
        )


class ProvisionTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.harness = Harness(self.upstream, self.tmp)
        self.first = self.upstream.commit()
        self.upstream.tag("v1", self.first)

    @property
    def directory(self):
        return source.managed_dir(ENGINE, "v1")

    def state(self):
        return source.read_state(self.directory)

    def test_first_build_checks_out_detached_builds_and_stamps(self):
        self.harness.provision("v1")
        self.assertEqual(self.harness.calls, [self.first])
        self.assertEqual(source.git_head(self.directory), self.first)
        self.assertTrue((self.directory / ".git").is_dir())
        state = self.state()
        self.assertEqual(state["revision"], "v1")
        self.assertEqual(state["commit"], self.first)
        self.assertEqual(state["config"], source.digest({"flag": "one"}))
        self.assertEqual(
            state["artifacts"][ARTIFACT]["sha256"],
            source.sha256_file(self.directory / ARTIFACT),
        )
        self.assertEqual((self.directory / "file.txt").read_text().count("patched"), 1)

    def test_a_second_run_changes_nothing(self):
        self.harness.provision("v1")
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), 1)
        self.assertEqual((self.directory / "file.txt").read_text().count("patched"), 1)

    def test_a_config_change_rebuilds(self):
        self.harness.provision("v1")
        self.harness.flag = "two"
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), 2)
        self.assertEqual(self.state()["config"], source.digest({"flag": "two"}))

    def test_a_corrupted_artifact_rebuilds_and_restores(self):
        self.harness.provision("v1")
        (self.directory / ARTIFACT).write_bytes(b"corrupted")
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), 2)
        self.assertEqual((self.directory / ARTIFACT).read_bytes(), b"payload")

    def test_a_deleted_artifact_rebuilds(self):
        self.harness.provision("v1")
        (self.directory / ARTIFACT).unlink()
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), 2)

    def test_a_moved_tag_keeps_the_locked_commit_and_says_so(self):
        self.harness.provision("v1")
        second = self.upstream.commit()
        self.upstream.tag("v1", second, move=True)
        (self.directory / ARTIFACT).unlink()  # force the rebuild that resolves the tag
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.harness.provision("v1")
        self.assertEqual(self.harness.calls, [self.first, self.first])
        self.assertEqual(self.state()["commit"], self.first)
        self.assertEqual(source.git_head(self.directory), self.first)
        self.assertIn("locked build stays", stderr.getvalue())
        self.assertIn("versions.env", stderr.getvalue())

    def test_moving_the_pin_to_the_new_commit_is_how_upgrades_happen(self):
        self.harness.provision("v1")
        second = self.upstream.commit()
        self.upstream.tag("v2", second)
        self.harness.provision("v2")
        self.assertEqual(self.harness.calls, [self.first, second])
        self.assertEqual(source.git_head(source.managed_dir(ENGINE, "v2")), second)
        # The old build survives: rollback is switching the pin back.
        self.assertTrue((source.managed_dir(ENGINE, "v1") / source.STATE_FILE).is_file())
        calls_before = len(self.harness.calls)
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), calls_before)

    def test_an_interrupted_build_leaves_no_state_and_recovers(self):
        self.harness.fail_after_patch = True
        with self.assertRaises(source.SourceError):
            self.harness.provision("v1")
        self.assertIsNone(self.state())
        self.harness.fail_after_patch = False
        self.harness.provision("v1")
        self.assertEqual(len(self.harness.calls), 2)
        self.assertIsNotNone(self.state())
        # The patch applied once on the failed run was reset before the rebuild applied it once.
        self.assertEqual((self.directory / "file.txt").read_text().count("patched"), 1)

    def test_a_full_hash_pin_builds_at_that_commit(self):
        second = self.upstream.commit()
        self.harness.provision(second)
        directory = source.managed_dir(ENGINE, second)
        self.assertEqual(source.git_head(directory), second)
        self.assertEqual(source.read_state(directory)["commit"], second)

    def test_an_unknown_revision_stamps_nothing(self):
        with self.assertRaises(source.SourceError):
            self.harness.provision("v9.9.9")
        self.assertIsNone(source.read_state(source.managed_dir(ENGINE, "v9.9.9")))

    def test_parallel_setups_of_one_engine_serialize(self):
        self.harness.provision("v1")  # build once so the second run only verifies

        started = threading.Event()
        done = threading.Event()

        def second_run():
            started.set()
            self.harness.provision("v1")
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
        self.addCleanup(lambda: os.environ.__setitem__("MAX_JOBS", saved) if saved is not None else os.environ.pop("MAX_JOBS", None))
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
