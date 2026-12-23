"""Finite supervisor. Invoke via run.ps1 from the project root."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

from . import environment as env, pipeline as pipe, publish
from .environment import ROOT, atomic, digest, write
from .state import Store, lock, active, Pause, Busy, key, load, utc, gpu

REAL = ROOT/"real"
SMOKE = ROOT/"smoke"
CONFIG = Path("configs/experiment.json")
STAGES = ("data", "teacher", "baseline", "pure", "reload_pure", "hybrid", "reload_hybrid",
          "original_test", "pure_test", "hybrid_test", "evaluation")
FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def config():
    c = load(CONFIG)
    assert c["seed"] >= 0 and 0 < c["max_new_tokens"] <= 128 and 1 <= c["pilot_epochs"] <= 3
    for name in ("pilot", "full", "smoke"):
        assert set(c[name]) == set(pipe.bench.SPLITS)
        assert all(type(v) is int and v >= 6 for v in c[name].values())
    return c


def code(*names):
    return key(*[digest(Path("src/distill")/(name+".py")) for name in names])


def fingerprint():
    return key(digest(CONFIG), digest(Path("requirements.txt")),
               [(str(f), digest(f)) for f in sorted(Path("src/distill").glob("*.py"))],
               [(str(f), digest(f)) for f in sorted(Path("tests").glob("test_*.py"))])


def issue(error):
    frames = traceback.extract_tb(error.__traceback__)
    line = next((f"{Path(f.filename).stem}.{f.lineno}" for f in reversed(frames)
                 if Path(f.filename).parent.name == "distill"), "worker")
    detail = str(error) if isinstance(error, (publish.Blocked, Stop)) else type(error).__name__
    return line+" "+detail


class Stop(Exception):
    pass


def checks():
    # No external repository or model access in this suite.
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                       capture_output=True, timeout=480, stdin=subprocess.DEVNULL,
                       env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"),
                       creationflags=FLAGS)
    out = p.stderr.decode(errors="replace")
    summary = [s for s in out.splitlines() if s.startswith(("Ran ", "OK", "FAIL:", "ERROR:", "FAILED"))]
    if p.returncode or "skipped=" in out:
        raise Stop("offline_tests_failed")
    return summary


def worker_env():
    return dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
                PYTHONUNBUFFERED="1", PYTHONUTF8="1")


def child(store, job, work):
    if "fingerprint" in store.info() and fingerprint() != store.info()["fingerprint"]:
        raise Stop("source_changed")
    write(work/"job.json", job)
    # Stages have independent process lifetimes. Save sanitized diagnostics only.
    args = [sys.executable, "-m", "distill.runner", "_child", str(store.root), str(work)]
    proc = subprocess.Popen(args, env=worker_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=FLAGS)
    store.set(child_pid=proc.pid)
    status = proc.wait()
    store.set(child_pid=None)
    if status == 73:
        raise Pause()
    if status:
        info = load(work/"error.json", {})
        raise Stop(info.get("reason", "child_exit_"+str(status)))
    return load(work/"result.json")


def isolated(root, work):
    store = Store(root)
    try:
        with lock(root/"child.lock"):
            job = load(work/"job.json")
            if job["action"] == "hardware":
                result = env.hardware()
            else:
                result = pipe.execute(store, job, work)
            write(work/"result.json", result)
    except Pause:
        return 73
    except Exception as error:
        write(work/"error.json", dict(reason=issue(error), time=utc()))
        return 1
    return 0


def intact(work, result):
    files = dict(result.get("files", {}))
    for k, f in (("labels_sha", "labels.db"), ("sealed_sha", "sealed.db")):
        if k in result:
            files[f] = result[k]
    return all((work/f).is_file() and digest(work/f) == sha for f, sha in files.items())


def stage(store, name, inputs, action):
    store.boundary()
    fp = key(name, inputs)
    work = store.root/(name+"-"+fp[:16])
    prior = store.valid(name, fp)
    if prior is not None:
        if not intact(work, prior):
            raise Stop("changed_artifact_"+name)
        return work, prior
    work.mkdir(parents=True, exist_ok=True)
    store.mark(name, fp, "running")
    store.set(stage=name, completed=0, remaining=None, step=None, epoch=None, best=None,
              validation_position=None, eta_seconds=None)
    start = time.monotonic()
    try:
        result = action(work)
        assert result and intact(work, result)
        write(work/"result.json", result)
    except BaseException as exc:
        state = "blocked" if isinstance(exc, (Pause, Stop)) else "failed"
        store.mark(name, fp, state, elapsed=time.monotonic()-start)
        raise
    store.mark(name, fp, "verified", work/"result.json", time.monotonic()-start)
    return work, result


def doctor():
    config()
    report = env.hardware()
    report["local_root"] = CONFIG.is_file() and Path(sys.prefix).resolve() == Path(".venv").resolve()
    report["peak_download_reserve_gib"] = 30
    report["destination"] = None
    try:
        publish.preflight()
        report["destination"] = publish.destination()
    except Exception:
        report["publication"] = "unverified"
    report["gpu_usage"] = gpu()
    report["ready"] = (report["local_root"] and report["matmul"] and report["vram_free_mib"] >= 9000 and
                       report["disk_free_gib"] >= (8 if (env.MODELS/"teacher.json").exists() else 30))
    write(ROOT/"doctor.json", report)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


def prepare(store):
    store.set(stage="hardware")
    machine = child(store, {"action": "hardware"}, store.root/"hardware")
    if machine["vram_free_mib"] < 9000:
        raise Stop("insufficient_free_cuda_memory")
    if not machine["nf4"]:
        machine = child(store, {"action": "hardware"}, store.root/"hardware")
    write(store.root/"machine.json", machine)
    pinned = load(store.root/"models.json", {})
    student = pinned.get("student") or load(env.MODELS/"student.json", {}).get("student")
    if not student:
        student = env.LLAMA if env.access() else env.FALLBACK
    teacher = pinned.get("teacher") or (env.PRIMARY if machine["nf4"] else env.SMALL)
    if teacher == env.PRIMARY and not machine["nf4"]:
        raise Stop("locked_teacher_requires_nf4")
    def progress(role, done, total):
        store.set(stage="prepare_"+role)
        store.progress(done, total)
    info = dict(dtype=machine["dtype"], gpu=machine["gpu"], nf4=teacher == env.PRIMARY)
    for role, slug in (("student", student), ("teacher", teacher)):
        store.set(stage="prepare_"+role, completed=0, remaining=None)
        info.update(env.acquire(role, slug, progress))
    if pinned and any(pinned[k] != info[k] for k in info if k != "gpu"):
        raise Stop("model_lock_changed")
    if not pinned:
        store.set(stage="teacher_warmup")
        for attempt in range(3):
            cfg = dict(info, smoke=False, seed=config()["seed"], max_new_tokens=config()["max_new_tokens"], repair=0)
            try:
                probe = child(store, dict(action="warmup", config=cfg), store.root/"warmup")
                store.event("teacher_warmup", "verified", str(round(probe["peak_mb"])))
                break
            except Stop as exc:
                store.event("teacher_warmup", "failed", issue(exc))
                if attempt == 2 or str(exc) == "source_changed":
                    raise
                if attempt == 0:
                    # Drop the failed CUDA context and retest the quantized kernel.
                    time.sleep(5)
                    child(store, {"action":"hardware"}, store.root/"hardware")
                elif info["nf4"]:
                    info.update(env.acquire("teacher", env.SMALL, progress), nf4=False)
                    store.event("teacher_fallback", "running", env.SMALL)
    write(store.root/"models.json", info)
    return info


def announce(store, title, message, files, status, lead=None):
    """Durable, idempotent outbox. An offline push never discards a later milestone."""
    packet = dict(title=title, message=message, files={k:v.decode() for k,v in files.items()},
                  status=status, lead=lead)
    ident = key(packet)
    queue = store.root/"outbox"
    if not any(queue.glob("*-"+ident+".json")):
        # A single writer owns the run lock. Windows clock ticks can repeat.
        sequence = max((int(p.stem.split("-")[0]) for p in queue.glob("*.json")), default=0)+1
        write(queue/(f"{sequence:08d}-"+ident+".json"), packet)
    flush(store)


def flush(store):
    if store.info().get("publication") == "paused":
        return
    for path in sorted((store.root/"outbox").glob("*.json")):
        if path.with_suffix(".sent").exists():
            continue
        packet = load(path)
        if path.stem.split("-")[-1] != key(packet):
            store.set(publication="paused")
            store.event("publication", "blocked", "outbox_integrity")
            break
        packet["files"] = {k:v.encode() for k,v in packet["files"].items()}
        if not release(store, **packet):
            break
        write(path.with_suffix(".sent"), dict(sha=store.info()["publication"], time=utc()))


def release(store, title, message, files, status, lead):
    try:
        publish.preflight()
        if publish.git("diff", "--name-only"):
            raise publish.Blocked("unrelated_edits")
        tracked = set(publish.git("ls-files").splitlines())
        for f in files:
            if f not in tracked and Path(f).exists() and Path(f).read_bytes() != files[f]:
                raise publish.Blocked("unexpected_file")
        progress = Path("PROGRESS.md").read_text(encoding="utf-8")
        line = "- "+message
        if line not in progress.splitlines():
            progress = progress.rstrip()+"\n"+line+"\n"
        readme = Path("README.md").read_text(encoding="utf-8")
        if lead is not None:
            head, tail = readme.split("<!-- measured -->")
            readme = (head+"<!-- measured -->\n"+lead.strip()+"\n<!-- end measured -->"+
                      tail.split("<!-- end measured -->")[1])
        text = "\n".join("**Status** · "+status if s.startswith("**Status**") else s
                         for s in readme.splitlines())+"\n"
        items = {"README.md": text.encode(), "PROGRESS.md": progress.encode(), **files}
        assert set(items) <= publish.paths()[1]
        for name, data in items.items():
            publish.scan(name, data)
        for name, data in items.items():
            atomic(Path(name), data)
        publish.commit(title, list(items), worker=True)
        sha = publish.publish()
        store.set(publication=sha)
        store.event("publication", "verified", sha)
        return True
    except Exception as exc:
        store.event("publication", "blocked", issue(exc))
        store.set(publication="paused")
        return False


def payload(name, values):
    return {"reports/"+name+".json": (json.dumps(values, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()}


def workflow(store, profile, info, repair=0, epochs=None):
    c = config()
    smoke = profile == "smoke"
    full = profile == "full"
    seed, counts = c["seed"], c[profile]
    epochs = epochs or (1 if smoke else c["pilot_epochs"])
    cfg = dict(info, smoke=smoke, profile=profile, seed=seed, epochs=epochs, repair=repair,
               max_new_tokens=4 if smoke else c["max_new_tokens"], model_code=code("models"))
    prefix = profile+"."
    store.plan([prefix+s for s in STAGES])
    def build(folder):
        audit = pipe.bench.build(folder, profile, counts, seed)
        store.progress(sum(counts.values()), sum(counts.values()))
        return dict(audit=audit, files={p.relative_to(folder).as_posix(): digest(p)
                                       for p in folder.rglob("*") if p.is_file() and p.name != "result.json"})
    data, result = stage(store, prefix+"data", (counts, seed, code("pricing", "benchmark")), build)
    audit = result["audit"]
    splits = audit["splits"]
    q = {s: d["questions_sha256"] for s, d in splits.items()}
    val = splits["validation"]
    def execute(name, fp, action=None, **extra):
        job = dict(config=cfg, action=action or name, data=str(data), **extra)
        return stage(store, prefix+name, fp, lambda w: child(store, job, w))
    while True:
        teacher_dir, teacher = execute("teacher", (q["train"], q["test"], pipe.policy(cfg, "teacher")))
        if teacher["passed"]:
            break
        if profile != "pilot" or cfg["repair"] >= 2:
            raise Stop("pilot_teacher_coverage")
        cfg["repair"] += 1
    store.set(**{profile+"_config": cfg})
    if full:
        stats = {k: teacher[k] for k in ("methods", "generation", "eligible", "settings")}
        announce(store, "Verify coverage of frozen full teacher labels",
                 f'Full teacher coverage verified. {teacher["eligible"]} of {counts["train"]} training answers eligible.',
                 payload("coverage", stats), "Full teacher labels verified. Student evaluation is pending.")
    base_policy = pipe.policy(cfg, "original")
    _, baseline = execute("baseline", (base_policy, q["validation"]))
    if full:
        announce(store, "Lock the untouched student revision and validation probe",
                 "Original student revision and local validation probe locked.",
                 payload("baseline", {k: v for k,v in baseline.items() if k != "_probe"}),
                 "Unmodified student locked. Adapter training is pending.")
    arms, dirs = {}, {}
    for arm in pipe.ARMS:
        fp = [teacher["labels_sha"], val, base_policy, epochs, q["train"]]
        if arm == "hybrid":
            fp.append(splits["train"]["references_sha256"])
            cfg["initial"] = arms["pure"]["initial_sha256"]
        dirs[arm], arms[arm] = execute(arm, fp, teacher_dir=str(teacher_dir))
        fit = arms[arm]
        assert fit["questions"] == teacher["eligible"]
        if arm == "hybrid":
            pipe.check_pair(arms, teacher["eligible"])
        execute("reload_"+arm, (fit["adapter_sha256"], base_policy, q["validation"]), "reload",
                system=arm, fit_dir=str(dirs[arm]), probe=fit["_probe"])
        if full:
            public = {k:v for k,v in fit.items() if k not in ("files", "_probe")}
            announce(store, "Verify "+arm+" adapter training and reload",
                     f'{arm.title()} adapter verified after {fit["steps"]} optimizer steps, including probe reload.',
                     payload(arm, public), arm.title()+" adapter verified. Held-out scoring is pending.")
    frozen = {"teacher": dict(path=str(teacher_dir/"sealed.db"), sha=teacher["sealed_sha"],
                              settings=teacher["settings"])}
    timings = {"teacher": teacher["inference"]}
    for system in ("original", "pure", "hybrid"):
        sha = arms[system]["adapter_sha256"] if system in arms else None
        probe = arms.get(system, baseline)["_probe"]
        work, pred = execute(system+"_test", (q["test"], pipe.policy(cfg, system, sha)), "predict",
                             system=system, probe=probe, frozen=True, adapter_sha=sha,
                             fit_dir=str(dirs.get(system, "")))
        frozen[system] = dict(path=str(work/"sealed.db"), sha=pred["sealed_sha"], settings=pred["settings"])
        timings[system] = pred["inference"]
    stages = {k[len(prefix):]: v["seconds"] for k, v in store.records().items()
              if k.startswith(prefix) and k != prefix+"evaluation"}
    if not smoke and store.info().get("fingerprint") != fingerprint():
        raise Stop("source_changed")
    report_inputs = (frozen, audit["fingerprint"], code("metrics", "report", "pipeline"), epochs, arms,
                     timings, stages, teacher["generation"]["seconds"])
    folder, result = stage(store, prefix+"evaluation", report_inputs, lambda w:
                           pipe.evaluate(data, frozen, cfg, arms, timings, stages, sum(stages.values()),
                                         teacher["generation"]["seconds"], w))
    assert pipe.rebuild(folder)
    store.set(**{profile+"_report": str(folder)})
    if not smoke:
        summary = (folder/"summary.md").read_text(encoding="utf-8")
        results = load(folder/"results.json")
        if profile == "pilot":
            choice = dict(epochs=pipe.schedule(arms), repair=cfg["repair"])
            stats = dict(results, choice=choice, coverage=teacher["methods"])
            announce(store, "Validate four local systems in the technical pilot",
                     f'Pilot verified on {counts["test"]} cases. Full schedule fixed at {choice["epochs"]} epoch(s).',
                     payload("pilot", stats), "Technical pilot complete. Full comparison is pending.", summary)
            return choice
        files = {"reports/results.json": (folder/"results.json").read_bytes(),
                 "reports/index.html": (folder/"index.html").read_bytes()}
        announce(store, "Report the paired held-out comparison and measured costs",
                 f'Full test scores verified on {counts["test"]} questions per system. Cached rebuild matched.',
                 files, "Full experiment verified. [Aggregate report](reports/index.html) · [Scores](reports/results.json)",
                 summary)
    return folder



def artifacts(store):
    verified = []
    assert store.info()["run_id"]
    for name, rec in store.records().items():
        if rec["status"] != "verified":
            continue
        result = store.valid(name, rec["fp"])
        folder = Path(rec["path"]).parent
        if not result or not intact(folder, result):
            raise Stop("artifact_check_"+name)
        if name.endswith(".evaluation"):
            pipe.rebuild(folder)
        verified.append(name)
    return verified


def verify_reports(store):
    folder = Path(store.info()["full_report"])
    return all((Path("reports")/name).is_file() and digest(Path("reports")/name) == digest(folder/name)
               for name in ("results.json", "index.html"))


def smoke():
    with lock(SMOKE/"worker.lock"):
        result = checks()
        print(*result, sep="\n")
        root = SMOKE/uuid.uuid4().hex[:12]
        store = Store(root)
        info = dict(teacher="Deterministic fixture", student="Tiny local Llama",
                    teacher_revision="fixture", student_revision="fixture",
                    dtype="float32", gpu="CPU fixture", nf4=False)
        store.set(state="running", stage="offline")
        with store.heartbeat():
            folder = workflow(store, "smoke", info)
            ok = artifacts(store)
            assert len(ok) == len(STAGES)
            store.set(state="verified")
        write(SMOKE/"verified.json", dict(fingerprint=fingerprint(), time=utc(), root=str(root)))
        print("Offline stages verified", len(ok), "Report", folder.as_posix()+"/index.html")
    return 0


def smoke_verified():
    receipt = load(SMOKE/"verified.json", {})
    if receipt.get("fingerprint") != fingerprint():
        return False
    return len(artifacts(Store(Path(receipt["root"])))) == len(STAGES)


def reconcile(store):
    try:
        sha = publish.publish()
        store.set(publication=sha)
        flush(store)
    except Exception as err:
        store.event("publication", "blocked", issue(err))
        store.set(publication="paused")


def wait_for_transfer(store):
    # An optional foreground cache warm-up may already own the downloads.
    import psutil
    deadline = time.monotonic()+8*3600
    while True:
        busy = False
        for p in psutil.process_iter(["name"]):
            if p.info["name"] != "python.exe":
                continue
            try:
                if p.cmdline()[-3:] == ["-m", "distill.environment", "fetch"] and Path(p.cwd()).resolve() == Path.cwd().resolve():
                    busy = True
                    break
            except (psutil.Error, OSError):
                continue
        if not busy:
            return
        progress = load(ROOT/"transfer.json", {})
        store.set(stage="download_"+progress.get("role", "weights"))
        store.progress(progress.get("done", 0), progress.get("size", 0))
        if time.monotonic() > deadline:
            raise Stop("download_timeout")
        time.sleep(10)


def worker(root):
    store = Store(root)
    with lock(root/"worker.lock"):
        with lock(root/"child.lock"):
            pass
        store.set(state="running", stage="preflight", pid=os.getpid(), last_error=None)
        with store.heartbeat():
            try:
                c = config()
                if not smoke_verified():
                    raise Stop("run_smoke_first")
                fp = fingerprint()
                store.set(config=c, source_revision=publish.git("rev-parse", "HEAD"), fingerprint=fp)
                store.plan([p+"."+s for p in ("pilot", "full") for s in STAGES])
                reconcile(store)
                if store.info().get("completed_fp") == fp and len(artifacts(store)) == 2*len(STAGES):
                    store.set(stage="complete", state="verified")
                    return 0
                store.boundary()
                wait_for_transfer(store)
                models = prepare(store)
                models["experiment_start"] = store.info().get("models", {}).get("experiment_start", time.time())
                store.set(models=models)
                choice = workflow(store, "pilot", models)
                store.set(schedule=choice)
                store.event("pilot", "verified", "frozen_schedule")
                store.boundary()
                if fingerprint() != fp:
                    raise Stop("source_changed")
                workflow(store, "full", models, **choice)
                assert len(artifacts(store)) == 2*len(STAGES)
                if not verify_reports(store):
                    store.set(publication="paused")
                store.set(state="verified", stage="complete", completed_fp=fp, remaining=0)
                store.event("full", "verified")
            except Pause:
                store.set(state="paused")
                store.event(store.info()["stage"], "blocked", "requested_pause")
            except Exception as err:
                store.set(state="blocked", last_error=issue(err))
                store.event(store.info()["stage"], "blocked", issue(err))
                print("Blocked", issue(err), flush=True)
                return 1
    return 0


def launch():
    REAL.mkdir(parents=True, exist_ok=True)
    with lock(REAL/"launcher.lock"):
        if active(REAL):
            print("Worker already running")
            return 0
        if not smoke_verified():
            raise Stop("run_smoke_first")
        store = Store(REAL)
        if store.info().get("completed_fp") == fingerprint():
            assert len(artifacts(store)) == 2*len(STAGES)
            reconcile(store)
            print("Full run already verified", store.info()["publication"])
            return int(store.info()["publication"] == "paused" or not verify_reports(store))
        (REAL/"pause").unlink(missing_ok=True)
        with (REAL/"stdout.log").open("ab") as out, (REAL/"stderr.log").open("ab") as err:
            worker_process = subprocess.Popen([sys.executable, "-m", "distill.runner", "_worker"],
                stdin=subprocess.DEVNULL, stdout=out, stderr=err, close_fds=True,
                creationflags=FLAGS | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                start_new_session=os.name != "nt")
        for _ in range(100):
            if active(REAL):
                print("Worker lock confirmed")
                return 0
            if worker_process.poll() is not None:
                return worker_process.returncode
            time.sleep(.15)
        raise Stop("worker_launch_timeout")


def verify():
    result = dict(tests=checks(), smoke=smoke_verified(), verified=[])
    if REAL.exists():
        store = Store(REAL)
        result["verified"] = artifacts(store)
        result["complete"] = (store.info().get("completed_fp") == fingerprint() and
                              len(result["verified"]) == 2*len(STAGES))
        if result["complete"]:
            folder = Path(store.info()["full_report"])
            for file in ("index.html", "results.json"):
                result["public_"+file] = (Path("reports")/file).exists() and digest(Path("reports")/file) == digest(folder/file)
    try:
        result["remote"] = publish.publish(push=False)
    except Exception as err:
        result["remote"] = issue(err)
    print(json.dumps(result, indent=2))
    return int(not result["smoke"] or not result.get("complete") or
               result["remote"] != publish.git("rev-parse", "HEAD") or
               not all(v for k, v in result.items() if k.startswith("public_")))


def main(command):
    if not __debug__:
        raise Stop("optimized_python_disallowed")
    if command == "_child":
        return isolated(Path(sys.argv[2]), Path(sys.argv[3]))
    if command == "_worker":
        return worker(REAL)
    if command == "status":
        print(json.dumps(Store(REAL).snapshot(check=True), indent=2))
        return 0
    if command == "pause":
        if active(REAL):
            atomic(REAL/"pause", b"pause")
            print("Pause requested at the next safe boundary")
        else:
            print("No active worker")
        return 0
    return {"doctor": doctor, "smoke": smoke, "start": launch, "resume": launch, "verify": verify}[command]()


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except Busy:
        print("A worker already owns the lock")
    except Exception as exc:
        print("Stopped", issue(exc))
        sys.exit(1)
