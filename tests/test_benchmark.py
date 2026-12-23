"""Checks on isolated, regenerated fixtures. No real run files are opened."""

import json
import math
import re
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from distill import benchmark as b


PROFILES = {"smoke": (12, 6, 6), "pilot": (120, 30, 60), "full": (3000, 450, 600)}


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        Path(".local").mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=".local")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def generate(self, profile="smoke", seed=42):
        counts = dict(zip(b.SPLITS, PROFILES[profile]))
        return b.build(self.root / profile, profile, counts, seed)

    def test_balance_ood_and_disjoint_families_across_profiles(self):
        cores, prompts, ids, families = {}, set(), set(), set()
        protocol = (Path(__file__).resolve().parents[1] / "docs" / "PROTOCOL.md").read_text(encoding="utf-8")
        for profile, sizes in PROFILES.items():
            audit = self.generate(profile)
            for split, count in zip(b.SPLITS, sizes):
                rows = b.questions(self.root / profile, split)
                self.assertEqual(len(rows), count)
                self.assertEqual(Counter(r["method"] for r in rows), dict.fromkeys(b.METHODS, count // 3))
                self.assertEqual(Counter(r["kind"] for r in rows), dict.fromkeys(b.KINDS, count // 2))
                self.assertEqual(len({r["family"] for r in rows}), count // 6)
                self.assertEqual(audit["splits"][split]["count"], count)
                digest = audit["splits"][split]["questions_sha256"]
                self.assertIn(f"| {profile.title()} | {split.title()} | `{digest}` |", protocol)
                expected = {"full": 120, "pilot": 12, "smoke": 6}[profile] if split == "test" else 0
                self.assertEqual(sum(r["ood"] for r in rows), expected)
                for r in rows:
                    self.assertEqual(split, r["split"])
                    self.assertNotIn("reference", r)
                    self.assertNotIn(r["prompt"], prompts)
                    self.assertNotIn(r["id"], ids)
                    prompts.add(r["prompt"])
                    ids.add(r["id"])
                    c = r["contract"]
                    self.assertEqual(c["sigma"] > 0.40, r["ood"])
                    if r["ood"]:
                        self.assertEqual(split, "test")
                        self.assertIn(round(c["sigma"] * 100), b.UNSEEN[profile])
                    core = (round(c["K"] / c["S"], 2), c["sigma"], c["T"])
                    group = (profile, split, r["family"])
                    self.assertEqual(cores.setdefault(core, group), group)
                group_ids = {r["family"] for r in rows}
                self.assertFalse(families & group_ids)
                families |= group_ids
        self.assertEqual(len(families), 714)
        self.assertEqual(len(prompts), 4284)

    def test_use_displayed_inputs_only(self):
        self.generate("pilot")
        folder = self.root / "pilot"
        rows = b.training_questions(folder)
        labels = b.references(folder, "train")
        self.assertEqual(set(labels), {r["id"] for r in rows})
        self.assertTrue(any(0 < label < 0.05 for label in labels.values()))
        self.assertEqual({r["steps"] for r in rows if r["method"] == "crr"}, {1, 2, 3, 5})
        self.assertEqual({r["style"] for r in rows if r["method"] == "crr"}, {"american", "european"})
        self.assertEqual({len(r["samples"]) for r in rows if r["method"] == "mc"}, {4, 8, 16})
        self.assertEqual({r["prompt"].split(" European")[0] for r in rows if r["method"] == "bs"},
                         set(b.INTRO))
        for row in rows:
            text = row["prompt"]
            self.assertIn(row["style"].capitalize() + " " + row["kind"], text)
            self.assertTrue(text.endswith(b.OUTPUT))
            displayed = {k: float(v) for k, v in re.findall(r"(S|K|r|q|sigma|T)=(-?[0-9.]+)", text)}
            self.assertEqual(displayed, row["contract"])
            expected = labels[row["id"]]
            self.assertEqual(expected, b.solve(row))
            if row["method"] == "mc":
                prices = json.loads(re.search(r"Terminal prices: (\[.*?\])", text)[1])
                self.assertEqual(prices, row["samples"])
                sign = 1 if row["kind"] == "call" else -1
                total = sum(max(sign * (s - displayed["K"]), 0) for s in prices)
                value = math.exp(-displayed["r"] * displayed["T"]) * total / len(prices)
                self.assertAlmostEqual(expected, value, places=10)
            elif row["method"] == "crr":
                self.assertIn(f'{row["steps"]} equal time step', text)

    def test_loader_isolation(self):
        self.generate()
        folder = self.root / "smoke"
        reader = Path.read_bytes
        with patch.object(Path, "read_bytes", autospec=True, side_effect=reader) as reads:
            for forbidden in ("test", "validation", "../test"):
                with self.assertRaises(ValueError):
                    b.training_questions(folder, forbidden)
            reads.assert_not_called()
            self.assertEqual(len(b.training_questions(folder)), 12)
            self.assertEqual([entry.args[0] for entry in reads.call_args_list],
                             [folder / "audit.json", folder / "train" / "questions.jsonl"])
            reads.reset_mock()
            b.references(folder, "train")
            self.assertEqual([entry.args[0] for entry in reads.call_args_list],
                             [folder / "audit.json", folder / "train" / "references.json"])

    def test_determinism_and_damage_detection(self):
        audit = self.generate()
        folder = self.root / "smoke"
        self.assertEqual(audit, self.generate())
        (folder / "train" / "questions.jsonl").write_bytes((folder / "test" / "questions.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "Changed benchmark file"):
            b.training_questions(folder)
        self.assertEqual(audit, self.generate())
        self.assertEqual(len(b.training_questions(folder)), 12)
        self.assertNotEqual(audit["fingerprint"], self.generate(seed=43)["fingerprint"])

    def test_counts_configurable(self):
        counts = {"train": 7, "validation": 3, "test": 13}
        b.build(self.root, "pilot", counts)
        for split, count in counts.items():
            self.assertEqual(len(b.questions(self.root, split)), count)
        for n in (-1, 0, 1.5, 40000):
            with self.assertRaises(ValueError):
                b.build(self.root, "pilot", dict(counts, train=n))
