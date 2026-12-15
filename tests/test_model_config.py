"""The shipped model registry: the Qwen3.8-Flash-Next entry, its position, and the
lists that mirror it."""
from __future__ import annotations

from pathlib import Path
import re
import unittest

import yaml

from local_ai.router.config import load_config

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = str(REPO / "config" / "models.yaml")
FLASH_NEXT = "Qwen3.8-Flash-Next"


class FlashNextRegistrationTest(unittest.TestCase):
    def setUp(self):
        self.model = load_config(CONFIG_PATH).models[FLASH_NEXT]

    def test_the_entry_registers_with_the_requested_settings(self):
        self.assertEqual(self.model.backend, "basalt")
        self.assertEqual(self.model.hf_repo, "jesdga/Qwen3.8-Flash-Next-Basalt")
        self.assertEqual(self.model.pack, "Qwen3.8-FN-NVFP4-DQ6_K.basalt")
        self.assertEqual(self.model.context_size, 262144)
        self.assertEqual(self.model.parallel, 1)
        self.assertEqual(self.model.model_options, ("kv=int8", "vision=dynamic", "ple-io=direct"))
        self.assertEqual(self.model.engine_args, ("--ram-reserve-mib", "4096"))
        self.assertEqual(self.model.endpoints, ("chat/completions", "completions", "responses"))
        self.assertEqual(self.model.startup_timeout, 900.0)
        self.assertEqual(self.model.stop_timeout, 60.0)

    def test_the_serve_command_line_carries_the_options_and_the_ram_reserve(self):
        # The shared mechanism passes the entry through unchanged: options to the
        # engine's own flags, engine_args after them, the pack from the shared cache.
        from local_ai.backends.basalt import server

        args = server.engine_args(self.model, "/cache/Qwen3.8-FN-NVFP4-DQ6_K.basalt")
        self.assertTrue(args[0].endswith("bin/basalt"))
        self.assertEqual(args[1:3], ["serve", "/cache/Qwen3.8-FN-NVFP4-DQ6_K.basalt"])
        self.assertEqual(args[args.index("--max-context") + 1], "262144")
        self.assertEqual(args[args.index("--max-running") + 1], "1")
        self.assertEqual(args[args.index("--kv") + 1], "int8")
        self.assertEqual(args[args.index("--vision") + 1], "dynamic")
        self.assertEqual(args[args.index("--ple-io") + 1], "direct")
        self.assertEqual(args[-2:], ["--ram-reserve-mib", "4096"])

    def test_the_entry_sits_between_qwen38_27b_and_qwen4_35b_a3b(self):
        raw = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
        ids = [item["id"] for item in raw["models"]]
        self.assertLess(ids.index("Qwen3.8-27B"), ids.index(FLASH_NEXT))
        self.assertLess(ids.index(FLASH_NEXT), ids.index("Qwen4-35B-A3B"))


class ModelListConsistencyTest(unittest.TestCase):
    """The README's table mirrors config/models.yaml: same models, same relative order."""

    def setUp(self):
        raw = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))
        self.yaml_ids = [item["id"] for item in raw["models"]]
        self.readme = (REPO / "README.md").read_text(encoding="utf-8")

    def test_every_model_is_listed_once_and_each_row_follows_the_config_order(self):
        lines = self.readme.splitlines()
        start = next(i for i, line in enumerate(lines) if line.startswith("| 用途 |"))
        listed = []
        for line in lines[start + 2:]:
            if not line.startswith("|"):
                break
            ids = re.findall(r"`([^`]+)`", line)
            for mid in ids:
                self.assertIn(mid, self.yaml_ids, f"the README lists {mid}, which the config does not")
            positions = [self.yaml_ids.index(mid) for mid in ids]
            self.assertEqual(positions, sorted(positions), f"a row drifts from the config order: {line}")
            listed.extend(ids)
        self.assertEqual(sorted(listed), sorted(self.yaml_ids))
        self.assertEqual(len(listed), len(self.yaml_ids))

    def test_the_count_sentence_matches_the_config(self):
        match = re.search(r"隨附的 (\d+) 個模型", self.readme)
        self.assertIsNotNone(match, "the README must state how many models ship with the config")
        self.assertEqual(int(match.group(1)), len(self.yaml_ids))


if __name__ == "__main__":
    unittest.main()
