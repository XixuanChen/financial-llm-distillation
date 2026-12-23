from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from distill import pipeline as pipe, runner
from distill.environment import atomic, write
from distill.state import Store, active, lock, Busy, Pause, Cache, key, load


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.db = Store(self.root)
        self.data = self.root/"data"
        self.counts = dict(train=12, validation=6, test=6)
        self.cfg = dict(smoke=True, profile="smoke", seed=42, epochs=1, teacher="fixture",
                        teacher_revision="a", student="fixture", student_revision="b",
                        max_new_tokens=4, dtype="float32", nf4=False, repair=0, gpu="CPU",
                        model_code="fixture")
        pipe.bench.build(self.data, "smoke", self.counts, 42)

    def test_lock_and_stage_invalidation(self):
        self.assertFalse(active(self.root))
        with lock(self.root/"worker.lock"):
            self.assertTrue(active(self.root))
            with self.assertRaises(Busy):
                with lock(self.root/"worker.lock"):
                    self.fail()
        called = []
        def action(work):
            called.append(1)
            return {"total": len(called)}
        for stage, seed in [("a", 42), ("a", 42), ("b", 42), ("a", 43), ("b", 42)]:
            runner.stage(self.db, stage, [seed], action)
        self.assertEqual(len(called), 3)
        self.assertEqual(sorted(runner.artifacts(self.db)), ["a", "b"])
        changed = Path(self.db.records()["a"]["path"])
        changed.write_text("{}")
        with self.assertRaises(runner.Stop):
            runner.artifacts(self.db)
        self.assertIsNotNone(self.db.valid("b", key("b", [42])))

    def test_offline_delivery_replay_once_in_order(self):
        self.db.set(publication="paused")
        for title in ("pilot","full","pilot"):
            runner.announce(self.db, title, "verified", {"reports/pilot.json": b"{}"}, title)
        with patch.object(runner, "release", return_value=True) as delivery:
            self.db.set(publication="pending")
            runner.flush(self.db)
            runner.flush(Store(self.root))
            self.assertEqual([c.kwargs["title"] for c in delivery.call_args_list], ["pilot","full"])

    def test_pause_reopen_cache_and_labels(self):
        path = self.root/"labels.db"
        rows = pipe.bench.training_questions(self.data)
        settings = pipe.policy(self.cfg, "teacher")
        model = pipe.models.Predictor(self.cfg, "teacher")
        original = model.predict
        seen = []
        def predict(question, retry=False):
            seen.append(question)
            if len(seen) == 3:
                (self.root/"pause").touch()
            return original(question, retry)
        model.predict = predict
        with self.assertRaises(Pause):
            pipe.infer(self.db, model, rows, path, settings, True)
        self.assertEqual(self.db.info()["completed"], 3)
        (self.root/"pause").unlink()
        pipe.infer(Store(self.root), model, rows, path, settings, True)
        self.assertEqual(seen, [r["prompt"] for r in rows])
        pure, valid = pipe.training_data(self.data, self.root, self.cfg, "pure")
        hybrid, _ = pipe.training_data(self.data, self.root, self.cfg, "hybrid")
        self.assertEqual(len(valid), 6)
        self.assertTrue(all(set(r)=={"id","prompt","teacher"} for r in pure))
        self.assertEqual(pure, [{k:v for k,v in x.items() if k!="reference"} for x in hybrid])
        with Cache(path) as cache:
            with self.assertRaises(ValueError):
                cache.get(rows[0], dict(settings, revision="changed"))
            with self.assertRaises(sqlite3.IntegrityError):
                cache.put(rows[0], settings, {"value":0})
            with cache.conn:
                cache.conn.execute("UPDATE predictions SET hash='invalid'")
            with self.assertRaises(ValueError):
                cache.get(rows[0], settings)

    def test_training_only_retry_and_no_price_filter(self):
        rows = pipe.bench.training_questions(self.data)
        class Stub:
            def predict(self, prompt, retry=False):
                return dict(text='{"price":-500}' if retry else 'invalid', seconds=1, peak_mb=2, tokens=3)
        out = pipe.infer(self.db, Stub(), rows, self.root/"labels.db", {}, True)
        self.assertTrue(all(x["value"] == -500 for x in out))
        self.assertEqual(pipe.costs(out)["seconds"], 24)
        held = pipe.bench.questions(self.data,"test")
        out = pipe.infer(self.db, Stub(), held, self.root/"test.db", {})
        self.assertTrue(all(not x["valid"] and "first" not in x for x in out))
        self.assertEqual(pipe.costs(out)["seconds"], 6)

    def test_pilot_gate_and_schedule(self):
        self.assertEqual(pipe.schedule({"pure":{"validation_coverage":[0.2,1,1]},
                                        "hybrid":{"validation_coverage":[0.4,1,1]}}), 2)
        failing = dict(self.cfg, profile="pilot")
        with patch.object(pipe.models.Predictor, "predict",
                          return_value=dict(text="invalid", tokens=1, seconds=1, peak_mb=2)):
            summary = pipe.labels(self.db, failing, self.data, self.root)
        self.assertFalse(summary["passed"])
        self.assertFalse((self.root/"sealed.db").exists())
        self.assertEqual(summary["methods"]["bs"]["excluded"], 4)

    def test_end_to_end_rebuild_without_inference(self):
        # Test orchestration independent of the separate CPU gradient and reload tests.
        def direct(store, job, work):
            return pipe.execute(store, job, work)
        def train(config, arm, folder, rows, validation, progress):
            for name in ("best.pt", "latest.pt", "final/adapter.pt"):
                atomic(folder/name, b"fixture")
            return dict(steps=1, epochs=1, passes=12 if arm=="pure" else 24, questions=12,
                        initial_sha256="a", adapter_sha256="b", base_sha256="c", validation=[0.5],
                        validation_coverage=[1], seconds=3, peak_mb=0, _probe='{"price":1}')
        class Model:
            def __init__(self,*args):
                pass
            def predict(self, prompt, retry=False):
                return dict(text='{"price":1}', tokens=1, seconds=.1, peak_mb=2)
        with patch.object(runner, "child", direct), patch.object(pipe.models, "Predictor", Model), \
             patch.object(pipe.models, "train", train):
            folder = runner.workflow(self.db, "smoke", self.cfg)
        with patch.object(runner, "child", side_effect=AssertionError("Repeated inference")):
            self.assertEqual(folder, runner.workflow(self.db, "smoke", self.cfg))
            self.assertTrue(pipe.rebuild(folder))
            self.assertEqual(len(runner.artifacts(self.db)), len(runner.STAGES))
        self.assertIn("Fixture", (folder/"index.html").read_text(encoding="utf-8"))
        metrics = load(folder/"results.json")
        metrics["metrics"]["overall"]["count"] += 1
        write(folder/"results.json", metrics)
        with self.assertRaises(AssertionError):
            pipe.rebuild(folder)
