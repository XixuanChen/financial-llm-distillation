"""Score a frozen four-system experiment. The returned object contains aggregates only."""

import math
from itertools import combinations
from numbers import Real

import numpy as np


SYSTEMS = ("teacher", "original", "pure", "hybrid")
PAIRS = tuple((a, b) for b, a in combinations(SYSTEMS, 2))
RESAMPLES = 5000


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _scores(errors, hits):
    n = len(errors)
    valid = errors[np.isfinite(errors)]
    k = len(valid)
    result = {
        "assigned": n,
        "valid": k,
        "coverage": k / n if n else None,
        "hits": int(hits.sum()),
        "hit_rate": float(hits.mean()) if n else None,
        "mae": None,
        "rmse": None,
        "median": None,
        "p95": None,
    }
    if k:
        # Scale before squaring to retain even extremely implausible finite predictions.
        scale = float(valid.max()) or 1.0
        normalized = valid / scale
        median, p95 = np.quantile(valid, [0.5, 0.95])
        result.update(
            mae=scale * float(normalized.mean()),
            rmse=scale * math.sqrt(float(np.mean(normalized**2))),
            median=float(median),
            p95=float(p95),
        )
    return result


def _pairwise(hits, families, rng):
    # Each sampled family contributes all its questions, preserving within-family
    # correlation as well as pairing between the four systems on the same row.
    group, counts = np.unique(families, return_inverse=True, return_counts=True)[1:]
    group = group.reshape(-1)
    k = len(counts)
    diff = np.array([hits[a].astype(int) - hits[b] for a, b in PAIRS]).T
    low = high = [None] * len(PAIRS)
    if k > 1:
        totals = np.zeros((k, len(PAIRS)), dtype=np.int64)
        np.add.at(totals, group, diff)
        draws = np.empty((RESAMPLES, len(PAIRS)))
        for start in range(0, RESAMPLES, 128):
            block = draws[start : start + 128]
            ids = rng.integers(k, size=(len(block), k))
            mult = np.zeros((len(block), k), dtype=np.int64)
            np.add.at(mult, (np.arange(len(block))[:, None], ids), 1)
            block[:] = (mult @ totals) / (mult @ counts)[:, None]
        low, high = np.quantile(draws, [0.025, 0.975], axis=0).tolist()
    results = []
    for i, (a, b) in enumerate(PAIRS):
        results.append({
            "left": a,
            "right": b,
            "left_only": int((diff[:, i] > 0).sum()),
            "right_only": int((diff[:, i] < 0).sum()),
            "difference": float(diff[:, i].mean()),
            "lower": low[i],
            "upper": high[i],
        })
    return k, results


def evaluate(rows, predictions, seed=42):
    """Score independent prices in dollars per share, keeping every assignment.

    `predictions` holds already parsed numbers, keyed first by system, then
    question ID. Missing, malformed or nonfinite predictions count as misses.
    Extra IDs (e.g. pilot data accidentally passed to full scoring) are errors.
    """
    rows = list(rows)
    ids = {r["id"] for r in rows}
    if not rows or len(ids) != len(rows):
        raise ValueError("Expected nonempty test data with unique question IDs")
    if set(predictions) != set(SYSTEMS) or any(set(p) - ids for p in predictions.values()):
        raise ValueError("Mismatched evaluation systems or unexpected prediction IDs")
    if any(r["family"] in ("", None) or not _finite(r["reference"]) or r["reference"] < 0 for r in rows):
        raise ValueError("Missing family or invalid reference")

    ref = np.array([r["reference"] for r in rows], dtype=float)
    tol = np.maximum(0.05, 0.01 * ref)
    families = np.array([r["family"] for r in rows])
    errors, hits = {}, {}
    for system in SYSTEMS:
        values = (predictions[system].get(r["id"]) for r in rows)
        prices = np.array([v if _finite(v) else np.nan for v in values], dtype=float)
        # Test the inclusive endpoints directly to avoid subtractive cancellation.
        hits[system] = (ref - tol <= prices) & (prices <= ref + tol)
        errors[system] = np.abs(prices - ref)
    common = np.logical_and.reduce([np.isfinite(err) for err in errors.values()])
    rng = np.random.default_rng(seed)

    def score(mask):
        n_families, pairs = _pairwise({s: hits[s][mask] for s in SYSTEMS}, families[mask], rng)

        def scores(subset):
            return {s: _scores(errors[s][subset], hits[s][subset]) for s in SYSTEMS}

        return {
            "count": int(mask.sum()),
            "families": n_families,
            "systems": scores(mask),
            "common_valid": scores(mask & common),
            "pairs": pairs,
        }

    def slices(field):
        groups = {}
        for i, row in enumerate(rows):
            if field == "style" and row["method"] != "crr":
                continue
            if field == "range":
                name = "held-out" if row["ood"] else "in-range"
            else:
                name = str(row[field])
            groups.setdefault(name, []).append(i)
        result = {}
        for name in sorted(groups):
            mask = np.zeros(len(rows), dtype=bool)
            mask[groups[name]] = True
            result[name] = score(mask)
        return result

    return {
        "protocol": {
            "bootstrap": "paired percentile by scenario family",
            "resamples": RESAMPLES,
            "seed": seed,
            "confidence": 0.95,
            "absolute_tolerance_usd": 0.05,
            "relative_tolerance": 0.01,
            "rates": "fractions",
            "errors": "USD per share",
        },
        "overall": score(np.ones(len(rows), dtype=bool)),
        **{"by_" + k: slices(k) for k in ("method", "moneyness", "maturity", "style", "range")},
    }
