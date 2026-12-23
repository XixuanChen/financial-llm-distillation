"""Local, synthetic, CPU-only tests. No external model files are opened."""

import importlib.util
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from distill import models as m


CONFIG = dict(smoke=True, seed=42, epochs=2, max_new_tokens=4, repair=0)


class FormatTests(unittest.TestCase):
    def test_exact_numeric_json(self):
        for value in (0, -4.3333, 0.0001, 100000.2):
            self.assertEqual(m.parse(m.answer(value)), value)
        self.assertEqual(m.answer(7), '{"price": 7.0000}')
        self.assertEqual(m.parse(' \n{"price":1E3}  '), 1000)
        for text in ('{"price":true}', '{"price":"1"}', '{"price":-Infinity}',
                     '{"price":NaN}', '{"price":1e500}', '{"price":1,"price":1}',
                     '{"price":0,"reason":""}', '{"Price": 2}', '{"price":null}',
                     '4.32', '[]', '[["price",1]]', 'JSON: {"price":1}', '',
                     'null', '{} {}', '~~~{"price":3}~~~', None):
            self.assertIsNone(m.parse(text))
        for value in (True, math.nan, math.inf, "42"):
            with self.assertRaises(ValueError):
                m.answer(value)

    def test_pure_excludes_reference(self):
        row = {"id": "a", "prompt": "contract", "teacher": 3.25}
        val = [{"id": "other"}]
        m._check_rows("pure", [row], val)
        for ref in (4.25, -1000, 900000):
            augmented = dict(row, reference=ref)
            self.assertEqual(m.targets(augmented, "pure"), [(m.answer(3.25), 1)])
            self.assertEqual(m.targets(augmented, "hybrid"),
                             [(m.answer(3.25), 0.5), (m.answer(ref), 0.5)])
            with self.assertRaises(ValueError):
                m._check_rows("pure", [augmented], val)
        for bad_rows, bad_val in (([row], [row]), ([row, row], val)):
            with self.assertRaises(ValueError):
                m._check_rows("pure", bad_rows, bad_val)

    def test_decoded_supervision_only(self):
        tok = m._Bytes()
        for repair in range(3):
            prefix = m._prefix(tok, "option α", repair)
            ids, labels = m.supervised(tok, "option α", m.answer(3.125), repair)
            self.assertEqual(prefix, ids[:len(prefix)])
            self.assertEqual(labels[:len(prefix)], [-100] * len(prefix))
            span = [v for v in labels if v != -100]
            self.assertEqual(tok.decode(span[:-1]), '{"price": 3.1250}')
            self.assertEqual(span[-1], tok.eos_token_id)
            self.assertEqual(ids[len(prefix):], span)
            self.assertEqual(m._prefix(tok, "option α", repair, True),
                             m._prefix(tok, "option α" + m.SUFFIX[repair] + m.RETRY))

    def test_fake_teacher(self):
        teacher = m.Predictor(CONFIG, "teacher")
        a = teacher.predict("pricing")["text"]
        self.assertIsNotNone(m.parse(a))
        self.assertEqual(a, teacher.predict("pricing")["text"])

    def test_validation_continues_at_next_item(self):
        validation = [{"prompt": p, "reference": 1.0} for p in ("first", "second")]
        state = dict(validation_position=0, hits=0, valid=0)
        with patch.object(m, "_generate", side_effect=[(m.answer(1), 1), ("bad", 1)]) as generate:
            with self.assertRaises(InterruptedError):
                m._validate(Mock(), None, CONFIG, validation, state,
                            Mock(side_effect=InterruptedError()))
            self.assertEqual(state, dict(validation_position=1, hits=1, valid=1))
            metrics = m._validate(Mock(), None, CONFIG, validation, state, Mock())
            self.assertEqual(metrics, (0.5, 0.5))
            self.assertEqual([call.args[3] for call in generate.call_args_list],
                             ["first", "second"])


@unittest.skipUnless(all(importlib.util.find_spec(dep) for dep in ("torch", "transformers", "peft")),
                     "Install the local training dependencies for the CPU gradient fixture")
class LocalFitTests(unittest.TestCase):
    def test_greedy_overrides_checkpoint_sampling(self):
        import torch
        tok, model = m._load(CONFIG, "student", False)
        model.eval()
        model.generation_config.do_sample = True
        model.generation_config.transformers_version = "4.57.6"
        before = torch.get_rng_state()
        result = m._generate(model, tok, CONFIG, "probe")
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(result, m._generate(model, tok, CONFIG, "probe"))

    def test_masked_loss_and_memorization(self):
        import torch

        tok, model = m._load(CONFIG, "student", True)
        adapter, base = m._parameters(model)
        frozen = m._hash_tensors(base)
        model.eval()
        target = m.answer(4)
        ids, labels = m.supervised(tok, "sample", target)
        with torch.no_grad():
            full = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).loss
            trimmed, count = m._loss(model, tok, "sample", target, 0)
            self.assertAlmostEqual(trimmed.item(), full.item(), places=5)
            self.assertEqual(count, len(target) + 1)
        # Accelerated rate only in this unit test. One repeated fixture should
        # become more probable while every frozen tensor stays byte-identical.
        optimizer = torch.optim.AdamW(adapter.values(), lr=0.01)
        for _ in range(30):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = m._loss(model, tok, "sample", target, 0)
            loss.backward()
            optimizer.step()
        self.assertLess(m._loss(model, tok, "sample", target, 0)[0].item(), full.item() - 0.1)
        self.assertEqual(m._hash_tensors(base), frozen)

    def test_resume_freshness_and_reload(self):
        class Pause(Exception):
            pass

        def interrupt(event):
            if event["step"] == 1:
                raise Pause()

        def interrupt_validation(event):
            if event.get("validation_position") == 1:
                raise Pause()

        rows = [{"id": str(i), "prompt": f"question {i}", "teacher": i + 1.1}
                for i in range(17)]
        validation = [{"id": "val", "prompt": "other", "reference": 5.1},
                      {"id": "second", "prompt": "another", "reference": 0.2}]
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            paused = root / "paused"
            with self.assertRaises(Pause):
                m.train(CONFIG, "pure", paused, rows, validation, interrupt)
            self.assertTrue((paused / "latest.pt").is_file())
            with self.assertRaises(RuntimeError):
                m.train(CONFIG, "pure", paused, rows[:-1], validation, lambda _: None)
            with self.assertRaises(Pause):
                m.train(CONFIG, "pure", paused, rows, validation, interrupt_validation)
            events = []
            recovered = m.train(CONFIG, "pure", paused, rows, validation, events.append)
            self.assertEqual(events[0]["step"], 2)
            self.assertEqual(events[0]["validation_position"], 2)
            self.assertEqual(recovered["steps"], 4)
            self.assertTrue((paused / "best.pt").is_file())
            direct = m.train(CONFIG, "pure", root / "direct", rows, validation, events.append)
            for key in ("train_loss", "validation", "adapter_sha256", "_probe"):
                self.assertEqual(recovered[key], direct[key])
            loaded = m.Predictor(CONFIG, "student", paused / "final")
            self.assertEqual(loaded.predict("other")["text"], recovered["_probe"])
            hybrid = m.train(CONFIG, "hybrid", root / "hybrid",
                             [dict(r, reference=2000.0) for r in rows], validation, events.append)
            for key in ("steps", "questions", "base_sha256", "initial_sha256"):
                self.assertEqual(hybrid[key], direct[key])
            self.assertEqual(hybrid["passes"], direct["passes"] * 2)
            self.assertGreater(hybrid["supervised_tokens"], direct["supervised_tokens"] * 2)
            self.assertNotEqual(hybrid["adapter_sha256"], direct["adapter_sha256"])
            self.assertNotEqual(direct["adapter_sha256"], direct["initial_sha256"])


if __name__ == "__main__":
    unittest.main()
