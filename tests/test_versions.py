"""The version pins in versions.env and how they are validated."""
from __future__ import annotations

import re
import unittest
from unittest import mock

from local_ai.backends import base, source
from .support import IsolatedTestCase


class VersionsEnvTest(IsolatedTestCase):
    def setUp(self):
        super().setUp()
        self.values = base.backend_versions()

    def test_every_engine_has_a_revision_pin(self):
        for key in ("LLAMA_CPP_REVISION", "BASALT_REVISION", "EDGE0_REVISION", "EDGE0_GGML_REVISION"):
            self.assertIn(key, self.values)
            self.assertTrue(self.values[key], f"{key} must not be empty")

    def test_release_pins_are_tags_and_dependency_pins_are_full_hashes(self):
        self.assertRegex(self.values["LLAMA_CPP_REVISION"], source.TAG_CHARS)
        self.assertRegex(self.values["EDGE0_REVISION"], source.TAG_CHARS)
        for key in ("BASALT_REVISION", "EDGE0_GGML_REVISION"):
            self.assertFullHash(self.values[key], key)

    def test_tag_pins_record_the_commit_they_were_locked_to(self):
        # A tag pin locks the source through the commit recorded beside it — the same
        # source on a fresh install, a cleared cache and offline reuse.  A full
        # commit-hash pin needs no record: the pin is its own commit.
        self.assertFullHash(self.values["LLAMA_CPP_COMMIT"], "LLAMA_CPP_COMMIT")
        self.assertFullHash(self.values["EDGE0_COMMIT"], "EDGE0_COMMIT")
        self.assertNotIn("BASALT_COMMIT", self.values)
        self.assertNotIn("EDGE0_GGML_COMMIT", self.values)

    def test_no_obsolete_install_pins_remain(self):
        for key in self.values:
            self.assertFalse(key.endswith("_SHA256"), f"{key} is a release-archive pin; git replaces it")
            self.assertNotEqual(key, "LLAMA_CPP_VERSION")
            self.assertNotEqual(key, "BASALT_VERSION")

    def test_revision_of_returns_each_pin(self):
        self.assertEqual(source.revision_of("llama_cpp"), self.values["LLAMA_CPP_REVISION"])
        self.assertEqual(source.revision_of("basalt"), self.values["BASALT_REVISION"])
        self.assertEqual(source.revision_of("edge0"), self.values["EDGE0_REVISION"])
        self.assertEqual(source.revision_of("edge0_ggml"), self.values["EDGE0_GGML_REVISION"])

    def test_a_malformed_revision_is_refused(self):
        # A name that is not a full hash and not tag-shaped: no whitespace, no dash-first.
        for bad in ("-x", "has space", "tab\tchar", "a b"):
            with mock.patch.object(base, "backend_versions", return_value={"LLAMA_CPP_REVISION": bad}):
                with self.assertRaises(source.SourceError) as caught:
                    source.revision_of("llama_cpp")
                self.assertIn("never a branch", str(caught.exception))

    def test_an_empty_revision_is_reported_as_missing(self):
        with mock.patch.object(base, "backend_versions", return_value={"LLAMA_CPP_REVISION": ""}):
            with self.assertRaises(source.SourceError) as caught:
                source.revision_of("llama_cpp")
            self.assertIn("missing from versions.env", str(caught.exception))

    def test_a_branch_shaped_name_fails_at_resolution(self):
        # "master" is tag-shaped, so the format check lets it through; resolving it against
        # the repository is what refuses it (see test_source's unknown-tag test), and the
        # lock means a deploy can never drift onto a branch even if a tag ever took its name.
        with mock.patch.object(base, "backend_versions", return_value={"LLAMA_CPP_REVISION": "master"}):
            self.assertEqual(source.revision_of("llama_cpp"), "master")

    def test_a_missing_pin_is_reported(self):
        with mock.patch.object(base, "backend_versions", return_value={}):
            with self.assertRaises(source.SourceError) as caught:
                source.revision_of("edge0")
            self.assertIn("EDGE0_REVISION", str(caught.exception))

    def test_slug_is_filesystem_safe_and_stable(self):
        self.assertEqual(source.slug("v1.1.1"), "v1.1.1")
        self.assertEqual(source.slug("feature/x"), "feature_x")
        self.assertEqual(source.slug("release 1.0-rc"), "release_1.0-rc")
        for bad in ("", ".", ".."):
            with self.assertRaises(source.SourceError):
                source.slug(bad)

    def test_digest_is_order_insensitive_and_value_sensitive(self):
        a = source.digest({"x": 1, "y": {"p": [1, 2]}})
        b = source.digest({"y": {"p": [1, 2]}, "x": 1})
        c = source.digest({"x": 2, "y": {"p": [1, 2]}})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertRegex(a, re.compile(r"^[0-9a-f]{64}$"))

    def test_sha256_file(self):
        path = self.tmp / "abc"
        path.write_bytes(b"abc")
        self.assertEqual(
            source.sha256_file(path),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )

    @staticmethod
    def assertFullHash(value: str, key: str) -> None:
        assert source.FULL_HASH.match(value), f"{key}={value!r} must be a full 40-character commit hash"
