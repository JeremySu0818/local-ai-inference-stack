"""The git plumbing: cloning, fetching, tag resolution, detached checkouts, tree restoration."""
from __future__ import annotations

import unittest

from local_ai.backends import source
from .support import FakeUpstream, IsolatedTestCase, git

ENGINE = "test_engine"


class ResolveTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.upstream = FakeUpstream(self.tmp)
        self.isolated_source(ENGINE, self.upstream)
        self.directory = self.tmp / "checkout"

    def test_a_fresh_clone_has_metadata_but_no_worktree_yet(self):
        first = self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        self.assertTrue((self.directory / ".git").is_dir())
        self.assertEqual(source.git_head(self.directory), first)
        self.assertFalse((self.directory / "file.txt").exists())

    def test_a_tag_resolves_to_its_commit(self):
        first = self.upstream.commit()
        self.upstream.tag("v1", first)
        source.ensure_repo(self.directory, ENGINE)
        self.assertEqual(source.resolve_commit(self.directory, ENGINE, "v1"), first)

    def test_a_moved_tag_is_fetched_and_resolves_to_the_new_commit(self):
        first = self.upstream.commit()
        self.upstream.tag("v1", first)
        source.ensure_repo(self.directory, ENGINE)
        second = self.upstream.commit()
        self.upstream.tag("v1", second, move=True)
        source.ensure_repo(self.directory, ENGINE)  # the refresh must not fail on the moved tag
        self.assertEqual(source.resolve_commit(self.directory, ENGINE, "v1"), second)

    def test_an_unknown_tag_names_versions_env(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        with self.assertRaises(source.SourceError) as caught:
            source.resolve_commit(self.directory, ENGINE, "v9.9.9")
        self.assertIn("versions.env", str(caught.exception))

    def test_a_full_hash_resolves_when_present(self):
        first = self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        self.assertEqual(source.resolve_commit(self.directory, ENGINE, first), first)

    def test_a_commit_the_clone_missed_is_fetched_by_sha(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        later = self.upstream.commit()  # after the clone: not in it yet
        self.assertEqual(source.resolve_commit(self.directory, ENGINE, later), later)

    def test_a_commit_that_exists_nowhere_fails_clearly(self):
        self.upstream.commit()
        source.ensure_repo(self.directory, ENGINE)
        missing = "f" * 40
        with self.assertRaises(source.SourceError) as caught:
            source.resolve_commit(self.directory, ENGINE, missing)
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
        self.assertEqual((self.directory / "file.txt").read_text(), f"revision 2\n")

    def test_moving_to_another_commit_replaces_the_tree(self):
        source.prepare_tree(self.directory, self.second)
        source.prepare_tree(self.directory, self.first)
        self.assertEqual(source.git_head(self.directory), self.first)
        self.assertEqual((self.directory / "file.txt").read_text(), f"revision 1\n")

    def test_an_unchanged_clean_tree_is_left_alone(self):
        source.prepare_tree(self.directory, self.first)
        before = (self.directory / "file.txt").stat().st_mtime_ns
        source.prepare_tree(self.directory, self.first)
        self.assertEqual((self.directory / "file.txt").stat().st_mtime_ns, before)


class GitHeadTest(IsolatedTestCase):
    def test_a_plain_directory_has_no_head(self):
        plain = self.tmp / "plain"
        plain.mkdir()
        self.assertIsNone(source.git_head(plain))
