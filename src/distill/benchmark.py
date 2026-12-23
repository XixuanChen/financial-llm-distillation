"""Generate disjoint scenario families, then render prompts and seal split labels."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .pricing import Contract, black_scholes, crr, sample_value, terminal_prices


SPLITS = ("train", "validation", "test")
METHODS = ("bs", "crr", "mc")
KINDS = ("call", "put")
TASKS = tuple(product(METHODS, KINDS))
# Mutually exclusive slots in the same seeded permutation, even across profiles.
SLOTS = {
    "full": {"train": range(8), "validation": range(8, 10), "test": range(10, 12)},
    "pilot": {"train": [12], "validation": [13], "test": [14]},
    "smoke": {"train": [15], "validation": [16], "test": [17]},
}
UNSEEN = {"full": (50, 55, 60, 65), "pilot": (42, 44, 46, 48), "smoke": (70, 72, 74, 76)}
YEARS_100 = (4, 8, 12, 18, 25, 33, 50, 67, 83, 100, 125, 150, 200)
INTRO = ("Price this", "Find the value of this", "Calculate the price of this")
OUTPUT = ('Return only a JSON object with one field "price", a number in dollars per '
          'share with four decimal places. No explanation or tools.')


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _id(value):
    return _digest(_json(value).encode())


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def _permutation(seed, vols):
    grid = list(product(range(70, 131, 3), YEARS_100, vols))
    rng = np.random.Generator(np.random.PCG64(seed))
    return [grid[int(i)] for i in rng.permutation(len(grid))]


def _families(profile, counts, seed):
    if profile not in SLOTS or set(counts) != set(SPLITS):
        raise ValueError("Unknown profile or split")
    if any(type(n) is not int or n <= 0 for n in counts.values()):
        raise ValueError("Each split needs a positive integer count")
    if type(seed) is not int or seed < 0:
        raise ValueError("Use a nonnegative integer seed")
    grid = _permutation(seed, range(10, 41, 2))
    reserved = iter(_permutation(seed, UNSEEN[profile]))
    assigned, cores, families = {}, set(), set()
    for split in SPLITS:
        slots = SLOTS[profile][split]
        available = iter(item for i, item in enumerate(grid) if i % 18 in slots)
        rng = np.random.Generator(np.random.PCG64([seed, slots[0], 917]))
        assigned[split] = []
        for i in range((counts[split] + 5) // 6):
            ood = split == "test" and i % 5 == 0
            core = next(reserved if ood else available, None)
            if core is None:
                raise ValueError("Requested count exceeds this profile's distinct scenario grid")
            ratio, maturity, vol = core
            spot = int(rng.integers(10, 41)) * 5
            c = Contract(float(spot), spot * ratio / 100, int(rng.integers(-1, 12)) / 200,
                         int(rng.integers(0, 7)) / 200, vol / 100, maturity / 100)
            family = _id(asdict(c))
            if core in cores or family in families:
                raise ValueError("Repeated or near-duplicate scenario family")
            cores.add(core)
            families.add(family)
            assigned[split].append((family, c, ood, int(rng.integers(2**63))))
    return assigned


def _render(family, c, ood, draw_seed, split, index, method, kind):
    style = "american" if method == "crr" and (index // 4 + index) % 2 else "european"
    steps = (1, 2, 3, 5)[index % 4] if method == "crr" else None
    samples = None
    if method == "mc":
        raw = terminal_prices(c, (4, 8, 16)[index % 3], draw_seed)
        samples = [float(f"{price:.4f}") for price in raw]
    task = f"{INTRO[draw_seed % 3]} {style.capitalize()} {kind}"
    if method == "bs":
        task += " using Black-Scholes."
    elif method == "crr":
        task += f" using a Cox-Ross-Rubinstein (CRR) tree with {steps} equal time step"
        task += "." if steps == 1 else "s."
    else:
        task += " by sample-based Monte Carlo valuation. Find the discounted sample mean payoff."
    inputs = (f"Spot S={c.S:.2f}, strike K={c.K:.2f}, annual continuously compounded "
              f"risk-free rate r={c.r:.3f}, continuous annual dividend yield q={c.q:.3f}, "
              f"annual volatility sigma={c.sigma:.2f}, maturity T={c.T:.2f} years. "
              "Rates and volatility are decimals. Prices are dollars per share.")
    if samples is not None:
        inputs += " Terminal prices: [" + ", ".join(f"{x:.4f}" for x in samples) + "]."
    prompt = "\n".join((task, inputs, OUTPUT))
    signed = (c.S / c.K - 1) * (1 if kind == "call" else -1)
    return {
        "id": _id([family, method, kind, prompt]), "family": family, "prompt": prompt,
        "method": method, "kind": kind, "style": style, "split": split, "ood": ood,
        "moneyness": "ATM" if abs(signed) <= 0.05 else ("ITM" if signed > 0 else "OTM"),
        "maturity": "short" if c.T < 0.25 else ("medium" if c.T <= 1 else "long"),
        "contract": asdict(c), "steps": steps, "samples": samples,
    }


def solve(row):
    """Use precisely the contract, depth and rounded observations visible in the prompt."""
    c, kind = Contract(**row["contract"]), row["kind"]
    if row["method"] == "bs":
        return black_scholes(c, kind)
    if row["method"] == "crr":
        return crr(c, kind, row["steps"], row["style"])
    if row["method"] == "mc":
        return sample_value(c, kind, row["samples"]).price
    raise ValueError("Unknown method")


def build(folder: Path, profile: str, counts: dict, seed: int = 42) -> dict:
    """Write an atomic manifest last. Readers reject torn or altered splits."""
    folder = Path(folder)
    families = _families(profile, counts, seed)
    audit = {"profile": profile, "counts": counts.copy(), "seed": seed, "splits": {}}
    prompts, ids = set(), set()
    for split, groups in families.items():
        rows = []
        for i, group in enumerate(groups):
            for method, kind in TASKS:
                if len(rows) >= counts[split]:
                    break
                row = _render(*group, split, i, method, kind)
                if row["id"] in ids or row["prompt"] in prompts:
                    raise ValueError("Duplicate prompt or question ID")
                prompts.add(row["prompt"])
                ids.add(row["id"])
                rows.append(row)
        data = "".join(_json(row) + "\n" for row in rows).encode()
        labels = (_json({row["id"]: solve(row) for row in rows}) + "\n").encode()
        audit["splits"][split] = {
            "count": len(rows), "families": len(groups), "ood": sum(row["ood"] for row in rows),
            "methods": dict(Counter(row["method"] for row in rows)),
            "kinds": dict(Counter(row["kind"] for row in rows)),
            "questions_sha256": _digest(data), "references_sha256": _digest(labels),
        }
        _write(folder / split / "questions.jsonl", data)
        _write(folder / split / "references.json", labels)
    audit["fingerprint"] = _id(audit)
    _write(folder / "audit.json", (_json(audit) + "\n").encode())
    return audit


def _read(folder, split, labels=False):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    folder = Path(folder)
    audit = json.loads((folder / "audit.json").read_bytes())
    if audit.pop("fingerprint") != _id(audit):
        raise ValueError("Changed benchmark manifest")
    name = "references.json" if labels else "questions.jsonl"
    data = (folder / split / name).read_bytes()
    field = "references_sha256" if labels else "questions_sha256"
    if _digest(data) != audit["splits"][split][field]:
        raise ValueError("Changed benchmark file")
    return data


def questions(folder, split):
    rows = [json.loads(line) for line in _read(folder, split).splitlines()]
    if any(row["split"] != split or "reference" in row for row in rows):
        raise ValueError("Split contamination")
    return rows


def references(folder, split):
    return json.loads(_read(folder, split, labels=True))


def training_questions(folder, split="train"):
    """Training's only question loader. It never opens references or evaluation data."""
    if split != "train":
        raise ValueError("Training can only read the train split")
    return questions(folder, "train")
