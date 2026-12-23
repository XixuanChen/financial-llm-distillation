"""Isolated stage workloads. Only scoring can open the held-out reference file."""
from pathlib import Path
import time

from . import benchmark as bench, metrics, models, report
from .environment import atomic, digest, write
from .state import Cache, key, load

ARMS = ("pure", "hybrid")
SYSTEMS = metrics.SYSTEMS


def policy(config, system, adapter=None):
    role = "teacher" if system == "teacher" else "student"
    return dict(system=system, revision=config[role+"_revision"], tokenizer=config[role+"_revision"],
                dtype=config["dtype"], nf4=bool(role == "teacher" and config["nf4"]),
                budget=config["max_new_tokens"], repair=config["repair"], seed=config["seed"],
                greedy=True, thinking=False, adapter=adapter, implementation=config["model_code"])


def infer(store, model, rows, dest, settings, training=False, offset=0, total=None):
    total = total or len(rows)
    assert all(r["split"] == ("train" if training else "test") for r in rows)
    if settings.get("dtype") in ("float16", "bfloat16"):
        import torch
        torch.cuda.reset_peak_memory_stats()
    processed = []
    t = time.monotonic()
    fresh = 0
    with Cache(dest) as cache:
        for i, row in enumerate(rows, offset+1):
            store.boundary()
            result = cache.get(row, settings)
            if result is None:
                result = dict(model.predict(row["prompt"]))
                result["value"] = models.parse(result["text"])
                if training and result["value"] is None:
                    first = result
                    result = dict(model.predict(row["prompt"], retry=True))
                    result.update(value=models.parse(result["text"]), first=first)
                result["valid"] = result["value"] is not None
                cache.put(row, settings, result)
                fresh += 1
            assert result["value"] == models.parse(result["text"])
            assert result["valid"] == (result["value"] is not None)
            processed.append(result)
            eta = round((time.monotonic()-t)*(total-i)/fresh) if fresh >= 20 else None
            store.progress(i, total, eta_seconds=eta)
    return processed


def costs(results):
    seconds = sum(r["seconds"] + r.get("first", {}).get("seconds", 0) for r in results)
    return dict(assigned=len(results), latency_ms=seconds*1000/len(results),
                throughput=len(results)/seconds if seconds else 0.0, seconds=seconds,
                tokens=sum(r["tokens"]+r.get("first", {}).get("tokens", 0) for r in results),
                peak_mb=max(r["peak_mb"] for r in results))


def labels(store, cfg, data, work):
    train = bench.training_questions(data)
    held = bench.questions(data, "test")
    settings = policy(cfg, "teacher")
    teacher = models.Predictor(cfg, "teacher")
    results = infer(store, teacher, train, work/"labels.db", settings, True, 0, len(train)+len(held))
    coverage = {}
    for method in bench.METHODS:
        subset = [r for q, r in zip(train, results) if q["method"] == method]
        valid = sum(r["valid"] for r in subset)
        coverage[method] = dict(assigned=len(subset), eligible=valid, excluded=len(subset)-valid,
                                retries=sum("first" in r for r in subset),
                                coverage=valid/len(subset) if subset else 0.0)
    ok = cfg["profile"] != "pilot" or all(c["coverage"] >= .90 for c in coverage.values())
    summary = dict(methods=coverage, generation=costs(results), repair=cfg["repair"], passed=ok,
                   eligible=sum(r["valid"] for r in results), settings=settings)
    if ok:
        assert summary["eligible"] > 0
        # Separate sealed cache. No scoring or feedback before checkpoint freeze.
        held_records = infer(store, teacher, held, work/"sealed.db", settings,
                             offset=len(train), total=len(train)+len(held))
        summary.update(inference=costs(held_records), sealed_sha=digest(work/"sealed.db"))
    summary.update(labels_sha=digest(work/"labels.db"))
    return summary


def training_data(data, label_dir, cfg, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    refs = bench.references(data, "train") if arm == "hybrid" else None
    rows = []
    with Cache(label_dir/"labels.db") as labels_db:
        for row in bench.training_questions(data):
            rec = labels_db.get(row, policy(cfg, "teacher"))
            if rec is None or rec["value"] != models.parse(rec["text"]):
                raise ValueError("Incomplete teacher labels")
            if not rec["valid"]:
                continue
            example = dict(id=row["id"], prompt=row["prompt"], teacher=rec["value"])
            if refs is not None:
                example["reference"] = refs[row["id"]]
            rows.append(example)
    valid_refs = bench.references(data, "validation")
    validation = [dict(id=r["id"], prompt=r["prompt"], reference=valid_refs[r["id"]])
                  for r in bench.questions(data, "validation")]
    return rows, validation


def execute(store, job, work):
    cfg = job["config"]
    action = job["action"]
    if action == "warmup":
        probe = models.Predictor(cfg, "teacher").predict(models.WARMUP)
        return dict(peak_mb=probe["peak_mb"], tokens=probe["tokens"])
    data = Path(job["data"])
    if action == "teacher":
        return labels(store, cfg, data, work)
    if action in ARMS:
        rows, val = training_data(data, Path(job["teacher_dir"]), cfg, action)
        def update(event):
            event.setdefault("validation_position", 0)
            store.progress(event["step"], event["total"], **{k: v for k, v in event.items() if k != "total"})
        result = models.train(cfg, action, work, rows, val, update)
        result["eligible_sha"] = key([r["id"] for r in rows])
        result["files"] = {n: digest(work/n) for n in ("latest.pt", "best.pt", "final/adapter.pt")}
        return result
    probe = bench.questions(data, "validation")[0]["prompt"]
    if action == "baseline":
        original = models.Predictor(cfg, "student")
        rec = original.predict(probe)
        store.progress(1, 1)
        return dict(revision=cfg["student_revision"], settings=policy(cfg, "original"),
                    _probe=rec["text"], peak_mb=rec["peak_mb"])
    system = job["system"]
    adapter = None if system == "original" else Path(job["fit_dir"])/"final"
    model = models.Predictor(cfg, "student", adapter)
    if model.predict(probe)["text"] != job["probe"]:
        raise ValueError("Probe mismatch on reload")
    if action == "reload":
        store.progress(1, 1)
        return dict(reloaded=True)
    if action != "predict" or not job["frozen"]:
        raise ValueError("Unfrozen evaluation")
    settings = policy(cfg, system, job["adapter_sha"])
    results = infer(store, model, bench.questions(data, "test"), work/"sealed.db", settings)
    return dict(inference=costs(results), sealed_sha=digest(work/"sealed.db"), settings=settings)


def check_pair(arms, n):
    for attr in ("eligible_sha", "steps", "base_sha256", "initial_sha256", "questions", "epochs"):
        assert arms["pure"][attr] == arms["hybrid"][attr]
    for arm in ARMS:
        result = arms[arm]
        assert result["questions"] == n
        assert result["passes"] == n*result["epochs"]*(2 if arm == "hybrid" else 1)
        assert result["initial_sha256"] != result["adapter_sha256"]


def schedule(arms):
    """Choose the earliest epoch maximizing pooled pilot validation format coverage."""
    curves = [arms[a]["validation_coverage"] for a in ARMS]
    assert len(curves[0]) == len(curves[1])
    return 1 + max(range(len(curves[0])), key=lambda i: sum(c[i] for c in curves))


def score(data, frozen, seed, measure=False):
    if set(frozen) != set(SYSTEMS):
        raise ValueError("Incomplete comparison")
    rows = bench.questions(data, "test")
    predictions = {}
    for name in SYSTEMS:
        spec = frozen[name]
        path = Path(spec["path"])
        assert digest(path) == spec["sha"]
        values = {}
        with Cache(path) as cache:
            for row in rows:
                rec = cache.get(row, spec["settings"])
                if not rec or "first" in rec or models.parse(rec["text"]) != rec["value"]:
                    raise ValueError("Missing or invalid test record")
                values[row["id"]] = rec["value"]
            assert len(values) == len(rows) == cache.conn.execute("SELECT count(*) FROM predictions").fetchone()[0]
        predictions[name] = values
    refs = bench.references(data, "test")
    assert set(refs) == {r["id"] for r in rows}
    for r in rows:
        r["reference"] = refs[r["id"]]
    timing = 0
    if measure:
        for row in rows:
            assert bench.solve(row) == row["reference"]
        for _ in range(10):
            start = time.perf_counter()
            for row in rows:
                bench.solve(row)
            timing += time.perf_counter() - start
        timing *= 1000/(10*len(rows))
    scores = metrics.evaluate(rows, predictions, seed)
    assert scores["overall"]["count"] == sum(x["count"] for x in scores["by_method"].values()) == len(rows)
    for s in SYSTEMS:
        assert scores["overall"]["systems"][s]["assigned"] == len(rows)
    return scores, timing


def rebuild(folder):
    manifest = load(folder/"evaluation.json")
    result = load(folder/"results.json")
    context = result["context"]
    metrics2, _ = score(Path(manifest["data"]), manifest["frozen"], context["seed"])
    assert metrics2 == result["metrics"]
    html = report.render(metrics2, context)
    assert html.encode() == (folder/"index.html").read_bytes()
    assert report.summary(metrics2, context) == (folder/"summary.md").read_text(encoding="utf-8")
    return True


def evaluate(data, frozen, cfg, arms, timings, stages, elapsed, label_seconds, folder):
    start = time.monotonic()
    result, solver_ms = score(data, frozen, cfg["seed"], True)
    for timing in timings.values():
        assert timing["assigned"] == result["overall"]["count"]
    context = {k: cfg[k] for k in ("profile", "seed", "epochs", "teacher", "student",
                                    "teacher_revision", "student_revision", "dtype", "nf4",
                                    "gpu", "max_new_tokens", "repair")}
    public = {a: {k: v for k, v in arm.items() if k not in ("files", "_probe")} for a, arm in arms.items()}
    scoring = time.monotonic() - start
    context.update(training=public, inference=timings, label_seconds=label_seconds,
                   stages=dict(stages, scoring=scoring), total_seconds=elapsed+scoring, solver_ms=solver_ms)
    if "experiment_start" in cfg:
        context["wall_seconds"] = time.time()-cfg["experiment_start"]
    write(folder/"evaluation.json", dict(data=str(data), frozen=frozen))
    write(folder/"results.json", dict(metrics=result, context=context))
    atomic(folder/"index.html", report.render(result, context).encode())
    atomic(folder/"summary.md", report.summary(result, context).encode())
    assert rebuild(folder)
    return dict(rebuilt=True, profile=cfg["profile"],
                files={n: digest(folder/n) for n in ("results.json", "evaluation.json", "summary.md", "index.html")})
