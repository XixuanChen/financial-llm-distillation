"""Independent synthetic contract references. All prices are dollars per share."""

from dataclasses import dataclass
from math import erfc, exp, expm1, isfinite, log, sqrt

import numpy as np


@dataclass(frozen=True)
class Contract:
    """Rates and volatility are annual decimals. Time is in years."""

    S: float
    K: float
    r: float
    q: float
    sigma: float
    T: float

    def __post_init__(self):
        if not all(map(isfinite, (self.S, self.K, self.r, self.q, self.sigma, self.T))):
            raise ValueError("Use finite contract inputs")
        if min(self.S, self.K) <= 0 or min(self.sigma, self.T) < 0:
            raise ValueError("Spot and strike must be positive, volatility and time nonnegative")


def _sign(kind):
    if kind not in ("call", "put"):
        raise ValueError("Expected call or put")
    return 1 if kind == "call" else -1


def black_scholes(c: Contract, kind: str) -> float:
    """European Black–Scholes price with continuous dividend yield."""
    sign = _sign(kind)
    spot, strike = c.S * exp(-c.q * c.T), c.K * exp(-c.r * c.T)
    width = c.sigma * sqrt(c.T)
    if width == 0:
        return max(sign * (spot - strike), 0.0)
    d1 = (log(c.S / c.K) + (c.r - c.q) * c.T) / width + width / 2
    d2 = d1 - width

    def cdf(z):
        return 0.5 * erfc(-z / sqrt(2))

    return max(0.0, sign * (spot * cdf(sign * d1) - strike * cdf(sign * d2)))


def crr(c: Contract, kind: str, steps: int, style: str = "european") -> float:
    """Finite Cox–Ross–Rubinstein tree, with exercise at nodes if American."""
    sign = _sign(kind)
    if type(steps) is not int or steps < 1:
        raise ValueError("Tree depth must be a positive integer")
    if style not in ("american", "european"):
        raise ValueError("Unknown exercise style")
    if c.T == 0:
        return max(0.0, sign * (c.S - c.K))
    dt = c.T / steps
    jump = c.sigma * sqrt(dt)
    if jump == 0:
        # A single deterministic path. Exercise dates remain on the stated grid.
        dates = range(steps + 1) if style == "american" else (steps,)
        return max(0.0, max(sign * (c.S * exp(-c.q * i * dt) -
                                    c.K * exp(-c.r * i * dt)) for i in dates))
    p = expm1((c.r - c.q) * dt + jump) / expm1(2 * jump)
    if not 0 <= p <= 1:
        raise ValueError("Invalid CRR transition probability for this depth")
    discount = exp(-c.r * dt)
    indices = np.arange(steps + 1)

    def exercise(depth):
        levels = c.S * np.exp((2 * indices[:depth + 1] - depth) * jump)
        return np.maximum(sign * (levels - c.K), 0.0)

    value = exercise(steps)
    for depth in reversed(range(steps)):
        value = discount * ((1 - p) * value[:-1] + p * value[1:])
        if style == "american":
            value = np.maximum(value, exercise(depth))
    return float(value[0])


@dataclass(frozen=True)
class Estimate:
    price: float
    stderr: float
    ci95: tuple[float, float]
    paths: int


def terminal_prices(c: Contract, paths: int, seed: int) -> np.ndarray:
    """Exact terminal draws under risk-neutral geometric Brownian motion."""
    if type(paths) is not int or paths < 1:
        raise ValueError("At least one terminal price is required")
    z = np.random.Generator(np.random.PCG64(seed)).standard_normal(paths)
    return c.S * np.exp((c.r - c.q - c.sigma**2 / 2) * c.T + c.sigma * sqrt(c.T) * z)


def sample_value(c: Contract, kind: str, samples) -> Estimate:
    """Discount payoffs from the supplied observations. CI is a normal approximation."""
    sign = _sign(kind)
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x) & (x >= 0)):
        raise ValueError("Supply at least two finite, nonnegative terminal prices")
    if c.T == 0:
        x = np.full(len(x), c.S)
    values = exp(-c.r * c.T) * np.maximum(sign * (x - c.K), 0.0)
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / sqrt(len(x)))
    return Estimate(mean, se, (mean - 1.96 * se, mean + 1.96 * se), len(x))


def monte_carlo(c: Contract, kind: str, paths: int, seed: int) -> Estimate:
    """Independent convergence check, separate from displayed-sample questions."""
    return sample_value(c, kind, terminal_prices(c, paths, seed))
