"""No model inference, downloads or training labels required."""

import math
import unittest
from dataclasses import replace

from distill.pricing import Contract, black_scholes, crr, monte_carlo, sample_value


class PricingTests(unittest.TestCase):
    c = Contract(100, 100, 0.05, 0, 0.20, 1)

    def test_known_prices(self):
        self.assertAlmostEqual(black_scholes(self.c, "call"), 10.4506, places=4)
        self.assertAlmostEqual(black_scholes(self.c, "put"), 5.5735, places=4)

    def test_bounds_parity_monotonicity(self):
        for rate in (-0.01, 0.05):
            for spot in (70, 100, 140):
                c = replace(self.c, S=spot, q=0.023, r=rate, T=1.75)
                s = spot * math.exp(-c.q * c.T)
                k = c.K * math.exp(-rate * c.T)
                call, put = (black_scholes(c, side) for side in ("call", "put"))
                self.assertAlmostEqual(call - put, s - k, places=11)
                self.assertTrue(max(s - k, 0) <= call <= s)
                self.assertTrue(max(k - s, 0) <= put <= k)
                up = replace(c, S=spot + 2)
                self.assertLess(call, black_scholes(up, "call"))
                self.assertGreater(put, black_scholes(up, "put"))
                for side in ("call", "put"):
                    self.assertLess(black_scholes(c, side), black_scholes(replace(c, sigma=0.3), side))

    def test_expiry_and_deterministic_limit(self):
        c = replace(self.c, S=90, T=0)
        for side, expected in (("put", 10), ("call", 0)):
            self.assertEqual(black_scholes(c, side), expected)
            self.assertEqual(crr(c, side, 3, "american"), expected)
            self.assertEqual(monte_carlo(c, side, 100, 15).price, expected)
        c = replace(self.c, q=0.01, sigma=0)
        expected = 100 * (math.exp(-0.01) - math.exp(-0.05))
        self.assertAlmostEqual(black_scholes(c, "call"), expected)
        self.assertAlmostEqual(crr(c, "call", 12), expected)
        self.assertAlmostEqual(monte_carlo(c, "call", 100, 15).price, expected)
        self.assertAlmostEqual(crr(replace(c, S=80), "put", 12, "american"), 20)

    def test_one_step_replication(self):
        # S goes to 125 or 80. Holding 25/45 shares and borrowing 80*(25/45)
        # replicates the call in both states at a zero rate.
        c = replace(self.c, r=0, sigma=math.log(1.25))
        self.assertAlmostEqual(crr(c, "call", 1), (100 - 80) * (25 / 45))

    def test_convergence_and_american_exercise(self):
        for side in ("call", "put"):
            c = replace(self.c, q=0.02)
            self.assertAlmostEqual(crr(c, side, 1500), black_scholes(c, side), delta=0.003)
            for steps in (1, 2, 3, 5, 40):
                for spot in (75, 100, 125):
                    x = replace(c, S=spot)
                    self.assertGreaterEqual(crr(x, side, steps, "american"), crr(x, side, steps))
        self.assertGreater(crr(self.c, "put", 5, "american"), crr(self.c, "put", 5))
        self.assertAlmostEqual(crr(self.c, "call", 40, "american"), crr(self.c, "call", 40))

    def test_explicit_samples(self):
        values = [85, 100, 105, 115]
        result = sample_value(self.c, "call", values)
        discount = math.exp(-0.05)
        self.assertAlmostEqual(result.price, 5 * discount)
        self.assertAlmostEqual(result.stderr, math.sqrt(150 / 3 / 4) * discount)
        self.assertAlmostEqual(result.ci95[0], result.price - 1.96 * result.stderr)
        self.assertAlmostEqual(result.ci95[1], result.price + 1.96 * result.stderr)
        self.assertAlmostEqual(sample_value(self.c, "put", values).price, 3.75 * discount)

    def test_seeded_convergence(self):
        # Predeclared tolerance per replication, independent of pilot or model outputs.
        for side in ("call", "put"):
            c = replace(self.c, q=0.015, T=1.5)
            for seed in (7, 42, 113, 771, 990):
                estimate = monte_carlo(c, side, 200_000, seed)
                self.assertEqual(estimate.paths, 200_000)
                self.assertLess(abs(estimate.price - black_scholes(c, side)), 4 * estimate.stderr)
        self.assertEqual(monte_carlo(self.c, "call", 32, 1), monte_carlo(self.c, "call", 32, 1))

    def test_invalid_inputs(self):
        for changes in (dict(K=0), dict(S=-1), dict(T=-1), dict(sigma=-0.1), dict(q=math.nan)):
            with self.assertRaises(ValueError):
                replace(self.c, **changes)
        for depth in (0, 1.5, True):
            with self.assertRaises(ValueError):
                crr(self.c, "call", depth)
        for rate in (0.4, -0.4):
            with self.assertRaises(ValueError):
                crr(replace(self.c, r=rate), "call", 1)
        with self.assertRaises(ValueError):
            crr(self.c, "put", 2, "unknown")
        with self.assertRaises(ValueError):
            black_scholes(self.c, "buy")
        for samples in ([1], [1, -1], [1, float("inf")]):
            with self.assertRaises(ValueError):
                sample_value(self.c, "put", samples)
