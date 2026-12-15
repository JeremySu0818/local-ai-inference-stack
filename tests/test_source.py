"""The git plumbing: tag resolution, cloning, offline reuse, detached checkouts, tree state."""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest import mock

from local_ai.backends import source
from .support import FakeUpstream, IsolatedTestCase, git

ENGINE = "test_engine"


class ResolveTagCommitTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)

    def test_an_annotated_tag_resolves_to_its_commit_not_its_tag_object(self):
        first = self.upstream.commit()
        self.upstream.tag("v1", first)  # annotated: the direct line is the tag object
        tag_object = git(self.upstream.repo, "rev-parse", "v1")
        self.assertNotEqual(tag_object, first)
        self.assertEqual(source.resolve_tag_commit(ENGINE, "v1"), first)

    def test_a_lightweight_tag_resolves_to_itself(self):
        first = self.upstream.commit()
        self.upstream.tag("v1", first, annotated=False)
        self.assertEqual(source.resolve_tag_commit(ENGINE, "v1"), first)

    def test_a_moved_tag_resolves_to_its_new_commit(self):
        first = self.upstream.commit()
        self.upstream.tag("v1", first)
        second = self.upstream.commit()
        self.upstream.tag("v1", second, move=True)
        self.assertEqual(source.resolve_tag_commit(ENGINE, "v1"), second)

    def test_an_unknown_tag_names_versions_env(self):
        self.upstream.commit()
        with self.assertRaises(source.SourceError) as caught:
            source.resolve_tag_commit(ENGINE, "v9.9.9")
        message = str(caught.exception)
        self.assertIn("v9.9.9", message)
        self.assertIn("versions.env", message)

    def test_a_transport_failure_is_reported_after_the_retries(self):
        with mock.patch.dict(source.REPOSITORIES, {ENGINE: "file:///nonexistent"}):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(source.SourceError) as caught:
                    source.resolve_tag_commit(ENGINE, "v1")
        self.assertIn("after", str(caught.exception))
        self.assertIn("attempt 4/5", stderr.getvalue())  # it really did retry


class LocalTagCommitTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.directory = self.tmp / "checkout"
        self.first = self.upstream.commit()

    def test_a_fetched_annotated_tag_peels_to_its_commit_locally(self):
        self.upstream.tag("v1", self.first)
        source.ensure_repo(self.directory, ENGINE)
        self.assertEqual(source.local_tag_commit(self.directory, "v1"), self.first)

    def test_a_fetch_refreshes_a_moved_tag_when_the_clone_must_be_updated(self):
        self.upstream.tag("v1", self.first)
        source.ensure_repo(self.directory, ENGINE, self.first)
        second = self.upstream.commit()
        self.upstream.tag("v1", second, move=True)
        # A commit the clone does not hold forces the fetch, and the fetch --tags
        # refreshes the moved tag on the way.  (A clone already holding the locked
        # commit is never fetched at all — that is the offline reuse.)
        third = self.upstream.commit()
        self.assertTrue(source.ensure_repo(self.directory, ENGINE, third))
        self.assertEqual(source.local_tag_commit(self.directory, "v1"), second)

    def test_a_tag_that_is_not_there_reads_as_absent(self):
        source.ensure_repo(self.directory, ENGINE)
        self.assertIsNone(source.local_tag_commit(self.directory, "v9.9.9"))


class EnsureRepoTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.directory = self.tmp / "checkout"

    def test_a_fresh_clone_has_metadata_but_no_worktree_yet(self):
        first = self.upstream.commit()
        self.assertTrue(source.ensure_repo(self.directory, ENGINE, first))
        self.assertTrue((self.directory / ".git").is_dir())
        self.assertFalse((self.directory / "file.txt").exists())

    def test_a_clone_holding_the_commit_is_left_alone_offline(self):
        first = self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE, first)
        # The upstream becomes unreachable: the commit is on disk, nothing may be asked
        # of it — this is what keeps a built stack working without a network.
        with mock.patch.dict(source.REPOSITORIES, {ENGINE: "file:///nonexistent"}):
            self.assertFalse(source.ensure_repo(self.directory, ENGINE, first))

    def test_a_commit_the_clone_missed_is_fetched(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        later = self.upstream.commit()  # after the clone: not in it yet
        self.assertTrue(source.ensure_repo(self.directory, ENGINE, later))
        self.assertTrue(source.commit_present(self.directory, later))

    def test_a_commit_off_every_branch_is_fetched_by_sha(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        git(self.upstream.repo, "checkout", "-qb", "orphan-work")
        later = self.upstream.commit()
        # Drop the branch: the commit is reachable from no advertised ref, so only a
        # fetch by SHA — the way versions.env locks one — can bring it in.
        git(self.upstream.repo, "update-ref", "-d", "refs/heads/orphan-work")
        self.assertTrue(source.ensure_repo(self.directory, ENGINE, later))
        self.assertTrue(source.commit_present(self.directory, later))

    def test_a_commit_that_exists_nowhere_fails_clearly(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        missing = "f" * 40
        with self.assertRaises(source.SourceError) as caught:
            source.ensure_repo(self.directory, ENGINE, missing)
        self.assertIn(missing, str(caught.exception))


class PrepareTreeTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.directory = self.tmp / "checkout"
        self.first = self.upstream.commit()
        self.second = self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)

    def test_checkout_detaches_at_the_commit_and_materializes_the_tree(self):
        source.prepare_tree(self.directory, self.first)
        self.assertEqual(source.git_head(self.directory), self.first)
        self.assertTrue((self.directory / "file.txt").is_file())
        # A detached HEAD has no symbolic ref: rev-parse --abbrev-ref says HEAD.
        branch = git(self.directory, "rev-parse", "--abbrev-ref", "HEAD")
        self.assertEqual(branch, "HEAD")

    def test_a_dirty_tree_is_reset_to_the_commit(self):
        source.prepare_tree(self.directory, self.second)
        (self.directory / "file.txt").write_text("local damage\n")
        source.prepare_tree(self.directory, self.second)
        self.assertEqual((self.directory / "file.txt").read_text(), "revision 2\n")

    def test_moving_to_another_commit_replaces_the_tree(self):
        source.prepare_tree(self.directory, self.second)
        source.prepare_tree(self.directory, self.first)
        self.assertEqual(source.git_head(self.directory), self.first)
        self.assertEqual((self.directory / "file.txt").read_text(), "revision 1\n")

    def test_an_unchanged_clean_tree_is_left_alone(self):
        source.prepare_tree(self.directory, self.first)
        before = (self.directory / "file.txt").stat().st_mtime_ns
        source.prepare_tree(self.directory, self.first)
        self.assertEqual((self.directory / "file.txt").stat().st_mtime_ns, before)


class TreeStateTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.directory = self.tmp / "checkout"
        self.first = self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        source.prepare_tree(self.directory, self.first)

    def test_a_clean_tree_has_no_drift(self):
        self.assertEqual(source.modified_tracked(self.directory), set())
        self.assertTrue(source.tree_matches(self.directory, self.first, ()))

    def test_a_modified_file_is_drift_and_dirty_allowed_gates_it(self):
        (self.directory / "file.txt").write_text("patched\n")
        self.assertEqual(source.modified_tracked(self.directory), {"file.txt"})
        self.assertFalse(source.tree_matches(self.directory, self.first, ()))
        self.assertTrue(source.tree_matches(self.directory, self.first, ("file.txt",)))

    def test_a_renamed_file_reports_its_new_path(self):
        git(self.directory, "mv", "file.txt", "moved.txt")
        self.assertEqual(source.modified_tracked(self.directory), {"moved.txt"})

    def test_a_wrong_commit_is_drift_even_on_a_clean_tree(self):
        other = self.upstream.commit()
        self.assertFalse(source.tree_matches(self.directory, other, ()))

    def test_a_status_that_cannot_run_is_an_error_not_an_empty_set(self):
        plain = self.tmp / "plain"
        plain.mkdir()
        with self.assertRaises(source.SourceError):
            source.modified_tracked(plain)

    def test_a_tree_that_cannot_be_inspected_does_not_match(self):
        plain = self.tmp / "plain"
        plain.mkdir()
        self.assertFalse(source.tree_matches(plain, self.first, ()))


class GitHeadTest(IsolatedTestCase):
    def test_a_plain_directory_has_no_head(self):
        plain = self.tmp / "plain"
        plain.mkdir()
        self.assertIsNone(source.git_head(plain))


class ToolchainTest(unittest.TestCase):
    """The identity's toolchain capture: real tools here, no cache or network involved."""

    def test_the_toolchain_names_the_compilers_and_the_cuda_toolkit(self):
        info = source.toolchain()
        self.assertEqual(set(info), {"cc", "c++", "nvcc"})
        # On a build machine each tool reports a version line; a missing one is None.
        self.assertTrue(any(value for value in info.values()))

    def test_a_missing_tool_reads_as_none_not_a_failure(self):
        with mock.patch("shutil.which", return_value=None):
            self.assertEqual(source.toolchain(), {"cc": None, "c++": None, "nvcc": None})

    def test_the_toolchain_key_is_stable_and_version_sensitive(self):
        self.assertRegex(source.toolchain_key(), r"^[0-9a-f]{64}$")
        self.assertEqual(source.toolchain_key(), source.toolchain_key())
        with mock.patch.object(source, "toolchain", return_value={"cc": "a", "c++": "a", "nvcc": None}):
            first = source.toolchain_key()
        with mock.patch.object(source, "toolchain", return_value={"cc": "b", "c++": "a", "nvcc": None}):
            self.assertNotEqual(source.toolchain_key(), first)


if __name__ == "__main__":
    unittest.main()
