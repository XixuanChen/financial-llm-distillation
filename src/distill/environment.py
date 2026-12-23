"""Fetch only immutable, verified official artifacts. No inference service."""
import concurrent.futures
from hashlib import sha256, sha1
import json
import os
from pathlib import Path
import re
import shutil
import sys
import threading
import time

ROOT = Path(".local")
MODELS = ROOT / "models"
PRIMARY = "Qwen/Qwen3-8B"
SMALL = "Qwen/Qwen3-4B"
LLAMA = "meta-llama/Llama-3.2-1B-Instruct"
FALLBACK = "Qwen/Qwen2.5-1.5B-Instruct"
MIB = 1024**2


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.partial")
    with temp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def write(path, obj):
    atomic(path, (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def check_space(size):
    if shutil.disk_usage(".").free < size + 6 * 1024**3:
        raise RuntimeError("insufficient_disk")


def digest(path, git_blob=False):
    h = sha1() if git_blob else sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url, path, size, checksum, headers, workers=10, progress=None):
    """Bounded ranged transfers. Save completed ranges across restarts."""
    import requests

    def valid(file):
        return file.is_file() and file.stat().st_size == size and digest(file, len(checksum) == 40) == checksum

    if valid(path):
        return
    work = path.parent / (".parts-" + checksum[:16])
    work.mkdir(parents=True, exist_ok=True)
    chunk = 16 * MIB
    offsets = list(range(0, size, chunk))
    check_space(size + sum(min(chunk, size-i) for i in offsets if not (work / str(i)).exists()))

    def get(i):
        end = min(size, i+chunk) - 1
        part = work / str(i)
        count = end - i + 1
        if part.exists() and part.stat().st_size == count:
            return count
        for attempt in range(4):
            try:
                hdr = dict(headers)
                if count < size:
                    hdr["Range"] = f"bytes={i}-{end}"
                with requests.get(url, headers=hdr, stream=True, timeout=(15, 75)) as r:
                    r.raise_for_status()
                    if count < size and r.headers.get("Content-Range") != f"bytes {i}-{end}/{size}":
                        raise ValueError("range")
                    payload = r.content
                    if len(payload) != count:
                        raise ValueError("short")
                    atomic(part, payload)
                    return count
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise RuntimeError("transfer_failed") from None
                time.sleep(2**attempt)
    total = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(get, i) for i in offsets]
        try:
            for result in concurrent.futures.as_completed(tasks):
                total += result.result()
                if progress:
                    progress(total, size)
        finally:
            for task in tasks:
                task.cancel()
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as out:
        for i in offsets:
            with (work / str(i)).open("rb") as part:
                shutil.copyfileobj(part, out, length=MIB)
        out.flush()
        os.fsync(out.fileno())
    if not valid(tmp):
        for i in offsets:
            (work / str(i)).unlink(missing_ok=True)
        raise RuntimeError("invalid_download")
    os.replace(tmp, path)
    for i in offsets:
        (work / str(i)).unlink(missing_ok=True)
    work.rmdir()


def access():
    from huggingface_hub import get_token
    import requests
    token = get_token()
    if not token:
        return False
    r = requests.head(f"https://huggingface.co/{LLAMA}/resolve/main/config.json",
                      headers={"Authorization": "Bearer " + token}, timeout=20)
    if r.status_code in (401, 403):
        return False
    r.raise_for_status()
    return True


def acquire(role, model, progress=None):
    import requests
    from huggingface_hub import get_token
    assert model in (LLAMA, FALLBACK, PRIMARY, SMALL)
    lock = MODELS / (model.split("/")[1] + ".json")
    headers = {}
    if model == LLAMA and get_token():
        headers = {"Authorization": "Bearer " + get_token()}
    if not lock.exists():
        for attempt in range(3):
            try:
                r = requests.get(f"https://huggingface.co/api/models/{model}?blobs=true",
                                 headers=headers, timeout=25)
                r.raise_for_status()
                meta = r.json()
                if meta["id"] != model or not re.fullmatch("[0-9a-f]{40}", meta["sha"]):
                    raise ValueError("identity")
                files = {}
                for item in meta["siblings"]:
                    name = item["rfilename"]
                    if not re.fullmatch(r"(?:model(?:-\d+-of-\d+)?\.safetensors|model\.safetensors\.index\.json|(?:tokenizer|tokenizer_config|config|generation_config|special_tokens_map|vocab)\.json|merges\.txt|chat_template\.jinja)", name):
                        continue
                    files[name] = [item["size"], item.get("lfs", {}).get("sha256") or item["blobId"]]
                assert "config.json" in files and "tokenizer.json" in files
                assert any(f.endswith(".safetensors") for f in files)
                write(lock, dict(model=model, revision=meta["sha"], files=files))
                break
            except requests.RequestException:
                if attempt == 2:
                    raise RuntimeError("metadata_failed") from None
                time.sleep(2**attempt)
    meta = json.loads(lock.read_text())
    revision = meta["revision"]
    assert model == meta["model"] and re.fullmatch("[a-f0-9]{40}", revision)
    dest = MODELS / revision
    files = meta["files"]
    size = sum(v[0] for v in files.values())
    check_space(sum(v[0] for n, v in files.items() if not (dest / n).exists()) +
                max([v[0] for n, v in files.items() if not (dest / n).exists()] or [0]))
    done = 0
    for name, (length, sha) in sorted(files.items(), key=lambda x: x[1][0]):
        if not re.fullmatch(r"[\w.-]+", name) or name.startswith("."):
            raise ValueError("filename")
        def report(n, count):
            if progress:
                progress(role, done+n, size)
        download(f"https://huggingface.co/{model}/resolve/{revision}/{name}",
                 dest / name, length, sha, headers, progress=report)
        done += length
        report(0, 0)
    info = {role: model, role+"_revision": revision, role+"_path": dest.as_posix()}
    write(MODELS / f"{role}.json", info)
    return info


def hardware(test=True):
    import psutil
    import importlib.metadata as md
    import platform
    from huggingface_hub import get_token
    packages = ["torch", "transformers", "numpy", "peft", "accelerate", "bitsandbytes",
                "huggingface_hub", "safetensors", "psutil"]
    versions = {pkg: md.version(pkg) for pkg in packages}
    report = dict(python=platform.python_version(), dependencies=versions,
                  disk_free_gib=round(shutil.disk_usage(".").free/1024**3, 1),
                  ram_free_gib=round(psutil.virtual_memory().available/1024**3, 1),
                  hf_credential=bool(get_token()))
    if test:
        import torch
        assert torch.cuda.is_available()
        report.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                      capability=list(torch.cuda.get_device_capability()),
                      vram_free_mib=torch.cuda.mem_get_info()[0]//MIB,
                      vram_total_mib=torch.cuda.mem_get_info()[1]//MIB)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        x = torch.ones((4, 128), device="cuda", dtype=dtype)
        assert (x @ x.T == 128).all().item()
        report.update(matmul=True, dtype=str(dtype).split(".")[-1])
        try:
            import bitsandbytes as bnb
            layer = bnb.nn.Linear4bit(128, 64, compute_dtype=dtype, quant_type="nf4").to("cuda")
            with torch.inference_mode():
                y = layer(x)
                assert y.is_cuda and y.shape == (4, 64) and y.isfinite().all().item()
            torch.cuda.synchronize()
            report["nf4"] = True
        except Exception as e:
            report.update(nf4=False, quant_error=type(e).__name__)
    return report


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "fetch":
            def progress(role, done, size):
                write(ROOT / "transfer.json", dict(role=role, done=done, size=size, time=time.time()))
            acquire("student", LLAMA if access() else FALLBACK, progress)
            acquire("teacher", PRIMARY, progress)
        else:
            info = hardware()
            write(ROOT / "hardware.json", info)
            print(json.dumps(info, indent=2))
    except Exception as err:
        print("Environment check failed", type(err).__name__,
              str(err) if re.fullmatch("[a-z_]+", str(err)) else "")
        sys.exit(1)
