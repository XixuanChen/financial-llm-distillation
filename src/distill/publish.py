"""Explicit, fail-closed publication. No access to model or run artifacts."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from .environment import ROOT, write

OWNER = "XixuanChen"
TARGETS = [OWNER + "/" + n for n in ("financial-llm-distillation", "derivatives-llm-distillation")]
PRIVATE = re.compile(
    r"(?i)(?:\b(?:gh[pousr]_|github_pat_|sk-(?:proj-)?|AKIA)[a-z0-9_-]{16,}"
    r"|\bhf_[a-z0-9]{16,}"
    r"|(?:api[_-]?key|password|secret|access[_-]?token)\s*[:=]\s*[^\s]{8,}"
    r"|https?://[^/\s]*@|-----BEGIN [A-Z ]*PRIVATE KEY|[a-z]:[\\/](?:users|windows)[\\/]"
    r"|/(?:home|Users)/[^/ ]+/|(?:[a-z0-9.-]+)@(?!(?:users\.noreply\.github\.com))[a-z0-9-]+\.[a-z.]+)"
)
IGNORED = ["Codex_Distillation_Prompt.md", "key_private.txt", "API_Key.env", ".local/run.db",
           "cache/model.safetensors", "data/test.jsonl", "reports/raw.jsonl", ".venv/foo.py",
           "docs/private.md", "logs/worker.log", "adapters/weights.pt"]


class Blocked(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Blocked(reason)


def run(*args, check=True, timeout=90):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="Never", GH_PROMPT_DISABLED="1",
               GH_NO_UPDATE_NOTIFIER="1", GH_HOST="github.com")
    env["PATH"] = str((ROOT / "gh/bin").resolve()) + os.pathsep + env["PATH"]
    p = subprocess.run(args, capture_output=True, env=env, timeout=timeout, stdin=subprocess.DEVNULL)
    if check:
        require(p.returncode == 0, "command_failed")
    return p.stdout.decode("utf-8").strip()


def git(*args, **kwargs):
    return run("git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
               *args, **kwargs)


def paths():
    obj = json.loads(Path("publication.json").read_text())
    return set(obj["source"]) | set(obj["summaries"]), set(obj["summaries"])


def scan(name, data):
    require(name in paths()[0] and Path(name).suffix in
            ("", ".json", ".md", ".ps1", ".py", ".txt", ".html"), "unapproved_file")
    require(len(data) <= 512 * 1024 and b"\x00" not in data, "size_or_type")
    content = data.decode("utf-8")
    require(not PRIVATE.search(content), "sensitive_text")
    if name.endswith(".json"):
        json.loads(content)
    if name.startswith("reports/"):
        require(not re.search(r'(?i)"(?:prompt|response|prediction|question_id|reference|label|text)"\s*:', content),
                "row_level_data")
        require(not re.search(r"(?i)<(?:script|iframe|object|embed)\b", content), "active_content")


def preflight():
    require(Path(git("rev-parse", "--show-toplevel")).resolve() == Path.cwd().resolve(), "wrong_root")
    require(git("branch", "--show-current") == "main", "wrong_branch")
    require(set(git("check-ignore", "--", *IGNORED).splitlines()) == set(IGNORED), "ignore_failed")
    require(not git("diff", "--cached", "--name-only"), "unexpected_staged_changes")
    require(git("config", "user.name") == OWNER and re.fullmatch(
        r"\d+\+"+OWNER+r"@users\.noreply\.github\.com", git("config", "user.email")), "author")
    require(set(git("ls-files").splitlines()) <= paths()[0], "unapproved_history")


def commit(message, names, worker=False):
    preflight()
    require(names and set(names) <= paths()[int(worker)], "path_rejected")
    require(not PRIVATE.search(message) and "\n" not in message, "unsafe_message")
    require(set(git("diff", "--name-only").splitlines()) <= set(names), "unexpected_tracked_changes")
    for name in names:
        f = Path(name)
        require(f.is_file() and f.resolve() == Path.cwd().resolve()/f and not f.is_symlink(), "not_regular")
        scan(name, f.read_bytes())
    git("add", "--", *names)
    changed = git("diff", "--cached", "--name-only").splitlines()
    require(set(changed) <= set(names), "staged_mismatch")
    if changed:
        git("diff", "--cached", "--check")
        for name in changed:
            text = git("show", ":"+name)
            scan(name, text.encode())
            require(text == Path(name).read_text(encoding="utf-8").strip(), "staged_content")
        diff = git("diff", "--cached", "--no-ext-diff", "--no-textconv")
        require(not PRIVATE.search(diff), "diff_rejected")
        git("commit", "--quiet", "-m", message, "--", *changed)
    return git("rev-parse", "HEAD")


def history():
    seen = set()
    for rev in git("rev-list", "HEAD").splitlines():
        identity = git("show", "-s", "--format=%an|%ae|%cn|%ce", rev).split("|")
        require(identity[::2] == [OWNER, OWNER] and all(
            re.fullmatch(r"\d+\+"+OWNER+r"@users\.noreply\.github\.com", s) for s in identity[1::2]),
            "history_identity")
        require(not PRIVATE.search(git("show", "-s", "--format=%B", rev)), "history_message")
        for row in git("ls-tree", "-r", rev).splitlines():
            info, name = row.split("\t")
            require(info.startswith("100644 blob ") and name in paths()[0], "history_entry")
            if (info, name) not in seen:
                scan(name, git("show", rev+":"+name).encode())
                seen.add((info, name))


def destination():
    repo = json.loads((ROOT/"repo.json").read_bytes())
    name = repo["full_name"]
    url = "https://github.com/"+name+".git"
    require(name in TARGETS and repo["clone_url"] == url and git("remote") == "origin" and
            git("remote", "get-url", "--all", "origin") == url and
            git("remote", "get-url", "--push", "--all", "origin") == url, "remote_identity")
    local = ROOT / "gh/bin/gh.exe"
    gh = str(local) if local.exists() else shutil.which("gh")
    require(gh and run(gh, "api", "user", "--jq", ".login") == OWNER, "account")
    result = json.loads(run(gh, "api", "repos/"+name))
    require(result["id"] == repo["id"] and result["full_name"] == name and
            result["visibility"] == "public", "repository_identity")
    return name


def tip(branch):
    ref = git("ls-remote", "--heads", "origin", "refs/heads/"+branch).split()
    return ref[0] if ref else None


def sync_remote(branch="main", push=True):
    head = git("rev-parse", "HEAD")
    remote = tip(branch)
    if remote != head:
        require(push, "pending")
        if remote:
            require(remote in git("rev-list", "HEAD").splitlines(), "divergence")
        git("push", "--quiet", "origin", "HEAD:refs/heads/"+branch)
    require(tip(branch) == head, "tip_mismatch")
    write(ROOT/"published.json", dict(sha=head, branch=branch, time=time.time()))
    return head


def publish(push=True):
    preflight()
    require(not git("diff", "--name-only"), "unexpected_tracked_changes")
    history()
    saved = ROOT/"published.json"
    branch = json.loads(saved.read_bytes())["branch"] if saved.exists() else "main"
    require(branch in ("main", "experiment"), "wrong_branch")
    for attempt in range(3):
        try:
            destination()
            return sync_remote(branch, push)
        except (Blocked, subprocess.TimeoutExpired) as exc:
            if attempt == 2 or str(exc) not in ("command_failed", "tip_mismatch"):
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    try:
        if sys.argv[1] == "commit":
            print(commit(sys.argv[2], sys.argv[3:]))
        else:
            print(publish(sys.argv[1] == "push"))
    except Exception as e:
        print("Publication paused", str(e) if isinstance(e, Blocked) else type(e).__name__)
        sys.exit(1)
