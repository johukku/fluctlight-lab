"""Check that GitHub received the exact version about to run. Reads public pages only."""
import datetime as dt
from email.utils import parsedate_to_datetime
import json
import re
import subprocess
import urllib.request

REPO, REF = "johukku/fluctlight-lab", "refs/heads/codex/phase1-foresight"
API = f"https://api.github.com/repos/{REPO}"


def fetch(url):
    """Return parsed JSON, the next page (if any) and GitHub's own clock."""
    req = urllib.request.Request(url, headers={"User-Agent": "receipt-check", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        link = re.search(r'<([^>]+)>; rel="next"', r.headers.get("Link") or "")
        return json.load(r), link and link.group(1), parsedate_to_datetime(r.headers["Date"])


def need(ok, reason):
    if not ok:
        raise RuntimeError("receipt: "+reason)


def events(get=fetch, limit=20, ref=REF):
    url, rows = f"{API}/activity?ref={ref}&per_page=100", []
    for _ in range(limit):
        page, url, _ = get(url)
        rows += page
        if not url:
            return rows
    raise RuntimeError("receipt: too many activity pages")


def received(rows, sha, ref=REF):
    """The earliest push or branch creation that left the ref at this exact commit."""
    hits = [r for r in rows if r["after"] == sha and r["ref"] == ref
            and r["activity_type"] in ("push", "branch_creation")]
    need(hits, f"no push event for {sha}")
    r = min(hits, key=lambda r: r["timestamp"])
    return {k: r[k] for k in ("id", "activity_type", "timestamp", "ref", "before", "after")}


def verify(root, plan_path, plan_commit, plan_sha256, get=fetch, run=None, ref=REF):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    git = run or git
    need(git("status", "--porcelain") == "", "working tree is not clean")
    head = git("rev-parse", "HEAD")
    tip = git("ls-remote", "origin", ref).split()
    need(tip and tip[0] == head, f"remote tip {tip[:1]} is not HEAD {head}")
    need(git("merge-base", plan_commit, head) == plan_commit, "plan commit is not an ancestor")
    rows = events(get, ref=ref)
    code, plan = received(rows, head, ref), received(rows, plan_commit, ref)
    tree, _, now = get(f"{API}/git/trees/{head}?recursive=1")
    need(not tree["truncated"], "GitHub returned a partial tree")
    remote = {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}
    local = {}
    for line in git("-c", "core.quotepath=off", "ls-tree", "-r", "HEAD").splitlines():
        meta, path = line.split("\t", 1)
        local[path] = meta.split()[2]
    need(remote == local, "file contents differ on GitHub")
    need(git("rev-parse", f"{plan_commit}:{plan_path}") == remote[plan_path], "plan changed after its commit")
    when = dt.datetime.fromisoformat(code["timestamp"].replace("Z", "+00:00"))
    clock = dt.datetime.now(dt.timezone.utc)
    need(when < now and when < clock, "receipt is not earlier than now")
    return dict(repo=REPO, ref=ref, execution=code, plan=plan, plan_commit=plan_commit, plan_path=plan_path,
                plan_blob=remote[plan_path], plan_sha256=plan_sha256, files_compared=len(local),
                checked_github_utc=now.isoformat(), checked_local_utc=clock.isoformat(timespec="seconds"))
