"""Fixtures exercise scoring and the offline report without loading any model."""

import json
import math
import unittest
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory

from distill import metrics, report


def fixtures():
    rows = [dict(id=f"question-{i}", family=f"family-{i // 2}", prompt="never embed this",
                 method=("bs", "crr", "mc")[i // 2], kind="put" if i % 2 else "call",
                 moneyness="ATM", maturity="short", style="american" if i == 2 else "european",
                 ood=i < 2, reference=v) for i, v in enumerate([0, 1, 10, 100, 3, 1])]
    values = dict(teacher=[0.05, 1.05, 9.90, 101, 4, 3],
                  original=[0.051, 1.051, 9.89, 101.01, 4, 3],
                  pure=[math.nan, math.inf, False, None, -2],
                  hybrid=[0, 1, 10, 100, 3])
    return rows, {s: {r["id"]: v for r, v in zip(rows, vs)} for s, vs in values.items()}


def context(profile="smoke"):
    info = {s: dict(latency_ms=v, throughput=1000 / v, peak_mb=50)
            for s, v in zip(metrics.SYSTEMS, [100, 40, 100, 50])}
    runs = {a: dict(validation=[0, .5], steps=4, seconds=60, peak_mb=500,
                    passes=48, supervised_tokens=96) for a in ("pure", "hybrid")}
    return dict(profile=profile, teacher="teacher", student="student", teacher_revision="fixture",
                student_revision="fixture", seed=42, epochs=2, dtype="bfloat16", nf4=True,
                max_new_tokens=16, gpu="fixture", training=runs, inference=info, solver_ms=.01,
                stages=dict(example_stage=10), label_seconds=40, total_seconds=1000)


class Tables(HTMLParser):
    def __init__(self):
        super().__init__()
        self.labels = []
        self.active = []

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.labels.append(dict(attrs).get("aria-label"))
        if tag in ("script", "img", "iframe", "link", "object"):
            self.active.append(tag)


class MetricsTests(unittest.TestCase):
    def test_tolerance_invalid_and_common(self):
        rows, preds = fixtures()
        scored = metrics.evaluate(rows, preds)
        group = scored["overall"]
        s = group["systems"]
        self.assertEqual(s["teacher"]["hits"], 4)
        self.assertEqual(s["original"]["hits"], 0)
        self.assertEqual(s["pure"]["valid"], 1)
        self.assertEqual(s["pure"]["mae"], 5)
        self.assertEqual(s["hybrid"]["hit_rate"], 5 / 6)
        self.assertEqual(s["hybrid"]["coverage"], 5 / 6)
        for system in metrics.SYSTEMS:
            self.assertEqual(group["common_valid"][system]["assigned"], 1)
        self.assertEqual(group["common_valid"]["hybrid"]["mae"], 0)
        self.assertEqual(scored["by_range"]["held-out"]["count"], 2)
        self.assertEqual(sum(g["count"] for g in scored["by_style"].values()), 2)
        self.assertEqual(scored["by_method"]["bs"]["families"], 1)
        self.assertIsNone(scored["by_method"]["bs"]["pairs"][0]["lower"])
        self.assertEqual(scored, metrics.evaluate(rows, preds))
        json.dumps(scored, allow_nan=False)

    def test_error_definitions_and_empty_support(self):
        rows, preds = fixtures()
        preds["pure"] = {}
        for i, row in enumerate(rows):
            preds["teacher"][row["id"]] = row["reference"] + i
            preds["hybrid"][row["id"]] = 1e250
        g = metrics.evaluate(rows, preds)["overall"]
        s = g["systems"]["teacher"]
        self.assertAlmostEqual(s["mae"], 2.5)
        self.assertAlmostEqual(s["rmse"], math.sqrt(55 / 6))
        self.assertAlmostEqual(s["median"], 2.5)
        self.assertAlmostEqual(s["p95"], 4.75)
        self.assertEqual(g["systems"]["hybrid"]["rmse"], 1e250)
        self.assertIsNone(g["systems"]["pure"]["mae"])
        self.assertEqual(g["systems"]["pure"]["hit_rate"], 0)
        self.assertEqual(g["common_valid"]["teacher"]["assigned"], 0)
        self.assertIsNone(g["common_valid"]["teacher"]["hit_rate"])

    def test_paired_resampling_keeps_families_intact(self):
        rows, preds = fixtures()
        for row in rows:
            # Each family has one hybrid win and one teacher win. Bootstrapping
            # independent questions instead of families would widen this interval.
            for s in ("hybrid", "teacher"):
                hit = (s == "teacher") == (row["kind"] == "call")
                preds[s][row["id"]] = row["reference"] + (0 if hit else 5)
        overall = metrics.evaluate(rows, preds)["overall"]
        pair = report._pair(overall, "hybrid", "teacher")
        self.assertEqual((pair["left_only"], pair["right_only"]), (3, 3))
        self.assertEqual((pair["lower"], pair["upper"]), (0, 0))
        # Clusters of sizes four and two still weight questions equally.
        for row in rows:
            row["family"] = "A" if row["method"] != "mc" else "B"
            preds["teacher"][row["id"]] = row["reference"] + 5 * (row["family"] == "A")
            preds["hybrid"][row["id"]] = row["reference"] + 5 * (row["family"] == "B")
        pair = report._pair(metrics.evaluate(rows, preds)["overall"], "hybrid", "teacher")
        self.assertEqual(pair["difference"], 1 / 3)
        self.assertEqual((pair["lower"], pair["upper"]), (-1, 1))

    def test_incompatible_inputs(self):
        rows, preds = fixtures()
        with self.assertRaises(ValueError):
            metrics.evaluate(rows + rows, preds)
        with self.assertRaises(ValueError):
            metrics.evaluate(rows, {"pure": {}})
        with self.assertRaises(ValueError):
            metrics.evaluate(rows[:-1], preds)
        rows[0]["reference"] = float("nan")
        with self.assertRaises(ValueError):
            metrics.evaluate(rows, preds)

    def test_offline_report_cached_rebuild(self):
        rows, preds = fixtures()
        with TemporaryDirectory() as folder:
            cache = Path(folder) / "metrics.json"
            data = metrics.evaluate(rows, preds)
            cache.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
            cached = json.loads(cache.read_bytes())
            self.assertNotIn("never embed", cache.read_text(encoding="utf-8"))
            self.assertNotIn("question-", str(data))
            for profile in report.PROFILES:
                cfg = context(profile)
                cfg["training"]["pure"]["_probe"] = "do not release"
                html = report.render(data, cfg)
                self.assertEqual(html, report.render(cached, cfg))
                page = Tables()
                page.feed(html)
                self.assertFalse(page.active)
                self.assertGreater(len(page.labels), 10)
                self.assertTrue(all(page.labels))
                self.assertNotIn("do not release", html)
                self.assertNotIn("never embed", html)
                self.assertIn("83.3%", html)
                self.assertIn(report.PROFILES[profile], report.summary(data, cfg))
                if profile == "smoke":
                    self.assertIn("Fixture data only", html)
                    self.assertNotIn("2,000", html)
                else:
                    self.assertIn("2,000", html)
                    self.assertIn("No speedup", html)
            cached["by_method"]["bs"]["count"] = 500
            with self.assertRaises(ValueError):
                report.render(cached, context())
