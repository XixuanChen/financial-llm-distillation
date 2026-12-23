# Windows runbook

The study uses one NVIDIA GPU, a project virtual environment, local model execution and a separate process per model stage. The only external operations are public package downloads, authorized model downloads and publication to the recorded GitHub repository. No model API or paid computing service is needed.

## Set up from a fresh checkout

Use 64-bit Python 3.12, Git and PowerShell 7 from a short writable project path. Run these commands in the repository root. A virtual environment does not require activation.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --cache-dir .local/pip --index-url https://download.pytorch.org/whl/cu128 "torch==2.10.0+cu128"
.\.venv\Scripts\python.exe -m pip install --cache-dir .local/pip -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\run.ps1 doctor
.\run.ps1 smoke
```

The reference installation used an existing Python 3.12.14 executable with `-m venv .venv`. The CUDA wheel was downloaded in resumable ranges and verified by SHA-256 against the official index before local installation. The commands above use pip to retrieve that same wheel. Dependency versions are in [requirements.txt](../requirements.txt).

The reference machine has a 16 GiB RTX 5080 Laptop GPU, compute capability 12.0 and driver 595.97. Shared system memory and integrated graphics do not contribute to the CUDA budget. Consult the [Windows PyTorch instructions](https://pytorch.org/get-started/locally/), [CUDA 12.8 wheel selector](https://pytorch.org/get-started/previous-versions/), [NVIDIA driver guidance](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) and [bitsandbytes Windows build targets](https://huggingface.co/docs/bitsandbytes/en/installation). Doctor checks the current free resources, the installed packages, a CUDA matrix product and an NF4 layer. It also checks publication separately. A missing publisher does not prevent local work.

Allow about 45 GiB free before setup. The two selected checkpoints total about 19.5 GB in decimal units. Assembly can temporarily require an extra copy of the largest shard, about 4 GB. The virtual environment, installer cache, adapter recovery files and safety margin use additional space. Every major download checks remaining space. The downloader verifies each file against its official pinned Git blob or LFS checksum. It retries a failed range at most three times after the first attempt.

The first run checks an existing Hugging Face login for the gated student. No credentials are needed for the selected public Qwen checkpoints. Model inference is offline with remote model code disabled. The worker checks the full teacher with a warm-up before generating labels. A failed quantized path gets a fresh process and kernel retest before the smaller teacher is tried. The chosen revisions are locked under `.local`. See [model cards and licenses](METHODS.md).

## Run and monitor

```powershell
.\run.ps1 start
.\run.ps1 status
.\run.ps1 pause
.\run.ps1 status
.\run.ps1 resume
.\run.ps1 verify
```

Run start after smoke succeeds. The launcher checks the smoke receipt against the current code, tests and configuration. A Windows background worker has no console input and redirects both output streams to ignored files. If a host does not keep detached workers alive, use the same entry point in the foreground.

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m distill.runner _worker
```

Status reads `.local/real/control.sqlite`, checks the OS locks and reports GPU utilization, stage, counts, step, validation best, last error, heartbeat and remote receipt. Heartbeats update `.local/real/status.json` every 20 seconds while running. Counts represent bytes during downloads, questions during inference and optimizer steps during training. The inference ETA appears after 20 new questions in a stage. The private event history and stage fingerprints remain in SQLite.

Pause takes effect at a safe boundary. Model loading, the current optimizer batch or an active transfer can take time to return. Check for the paused state before resuming. The lock prevents a second active worker. Resume also covers a terminated session. It reopens the verified caches and restores adapter, optimizer, scheduler, scaler, random state, epoch, step and data position. Keep `.local` intact. A heartbeat demonstrates current liveness only. Sleep, shutdown, a reboot or lost permissions may interrupt work.

Smoke uses isolated CPU fixtures under `.local/smoke`. It exercises real gradient updates, cache interruption, model checkpoint interruption, adapter reload and a cached report rebuild. No smoke output is eligible for publication. For a verbose offline test run use the following commands.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Verify runs tests and checks existing artifacts and the remote tip without starting model jobs. An incomplete experiment or an unverified remote returns a nonzero exit code. Cached scoring reads the four prediction databases, checks their hashes and assignment IDs and recomputes metrics and HTML. It does not generate predictions. A completed run is terminal for identical inputs. Changed inputs require a new smoke receipt. Stage fingerprints let unchanged stages reuse their local results.

## Experiment decisions

[Configuration](../configs/experiment.json) fixes the seed, count profiles and generation budget. The [split audit](PROTOCOL.md) and [training note](TRAINING.md) cover sampling and objectives. The pilot fits both arms for three epochs. Choose the earliest epoch with the highest combined pilot validation **format coverage**. This rule uses neither solver accuracy nor held-out outcomes to set the full schedule. The final scheduled checkpoint is always primary.

The teacher training gate checks 90% valid answers for each method after the one permitted format retry. Two additional pilot protocols are available. Failed attempts stay in distinct local caches. Both arms train on all eligible IDs without replacement or solver-based filtering. Each test prediction is cached once. A missing cache record means work remains. An assigned prediction with no valid number counts as a miss. Test labels are joined only after both reload checks pass.

## Publication and recovery

The original publisher binds the numerical GitHub repository ID, owner, HTTPS URL and visibility in ignored local state. A checkout without those private bindings cannot publish automatically. The publishing routine checks the existing sign-in, no-reply author, working tree, remote ancestry and all reachable files. It uses an explicit allowlist and rejects unexpected edits. It never force-pushes. GitHub Actions are not involved.

The worker queues aggregate releases in a durable local outbox. Authentication failure, changed files or divergent history suspend publication while the computation continues. Resolve the reported condition without discarding local work. Run `.\run.ps1 resume` to reconcile the remote and retry queued releases, even after local completion. A successful push requires a matching remote tip. The local SHA and timestamp are outside Git.

All weights, responses, adapters, records, bulk prompts, logs and runtime data belong under the ignored project directories. Git exclusions do not control third-party folder synchronization. Use a local directory whose synchronization policy is appropriate for the data.
