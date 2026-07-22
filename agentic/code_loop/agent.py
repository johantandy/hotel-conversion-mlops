"""
agent.py — autonomous code-improvement agent (Deliverable #4, code loop).

Given a task, the agent works INSIDE a throwaway git worktree (off HEAD, on a new branch), reads
the repo, edits ONLY within the scope fence (config.ScopePolicy), and must make its change
`py_compile` (+ an optional check command) before it may finalize. On finalize it commits to the
branch and opens a PR (`gh pr create`) — or, if there's no remote/gh yet, prints the exact push +
PR commands. It NEVER edits your working tree, NEVER touches `main`, and NEVER merges: the PR is the
human-approval gate. Design: archive/AUTONOMOUS_LOOP.md.

Same auth as the model loop: anthropic SDK reads ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN +
ANTHROPIC_BASE_URL (LiteLLM). Model via AGENTIC_MODEL. The anthropic import is guarded so this file
imports / py_compiles without the SDK.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from config import default_policy, ScopePolicy  # noqa: E402
from tools import WorkspaceTools, ScopeError  # noqa: E402

DEFAULT_MODEL = os.environ.get("AGENTIC_MODEL", "claude-sonnet-5")
_MAX_TOKENS = 8000
_MAX_ROUNDS = 24            # tool-call rounds (code editing needs more than model tuning)
_TOKEN_BUDGET = 400_000
_WALL_CLOCK_S = 900.0


# ---------------------------------------------------------------------------
# git worktree lifecycle — isolation from the user's working tree + main
# ---------------------------------------------------------------------------
def _git(args: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)


def _slug(task: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")
    return (s[:40] or "change").rstrip("-")


def _mark_safe(path: str) -> None:
    """Register `path` with git's safe.directory — but ONLY when the repo's owner differs from the
    running uid (e.g. root inside a container over a host-owned bind mount), where git's dubious-
    ownership guard would otherwise block rev-parse/commit. Skipped on a normal host (owner matches),
    so we never pollute the user's global gitconfig. git reads safe.directory only from global/system
    config (not `-c`), so we must add it to the (ephemeral, in-container) global config."""
    try:
        if os.stat(_REPO_ROOT).st_uid != os.geteuid():
            _git(["config", "--global", "--add", "safe.directory", path], _REPO_ROOT)
    except Exception:
        pass  # best-effort; a real ownership problem will still surface at the git op


def _setup_worktree(branch: str) -> str:
    """Create a clean worktree off HEAD on `branch`. Returns the worktree path."""
    _mark_safe(_REPO_ROOT)  # before rev-parse — the main repo may itself be host-owned
    if _git(["rev-parse", "--is-inside-work-tree"], _REPO_ROOT).returncode != 0:
        raise RuntimeError("not a git repo — run `git init` + an initial commit first")
    wt = os.path.join(_REPO_ROOT, ".agentic_worktrees", branch.replace("/", "_"))
    os.makedirs(os.path.dirname(wt), exist_ok=True)
    if os.path.exists(wt):
        _git(["worktree", "remove", "--force", wt], _REPO_ROOT)
    res = _git(["worktree", "add", "-b", branch, wt, "HEAD"], _REPO_ROOT)
    if res.returncode != 0:
        # branch may already exist — try attaching without -b
        res = _git(["worktree", "add", wt, branch], _REPO_ROOT)
        if res.returncode != 0:
            raise RuntimeError(f"git worktree add failed: {res.stderr.strip()}")
    _mark_safe(wt)  # the linked worktree is a separate path git ownership-checks
    return wt


def _teardown_worktree(wt: str) -> None:
    _git(["worktree", "remove", "--force", wt], _REPO_ROOT)


def _repo_tree(policy: ScopePolicy, root: str) -> str:
    """Compact listing of the editable areas, for the agent's initial context."""
    lines = []
    for prefix in policy.allow_prefixes:
        base = os.path.join(root, prefix)
        if not os.path.isdir(base):
            lines.append(f"{prefix} (empty)")
            continue
        for dirpath, _dirs, files in os.walk(base):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/")
                if policy.is_readable(rel) and rel.endswith((".py", ".md")):
                    lines.append(rel)
    return "\n".join(sorted(lines)) or "(no editable files found)"


# ---------------------------------------------------------------------------
# LLM tool schema + prompts
# ---------------------------------------------------------------------------
def _tool_defs() -> list[dict]:
    return [
        {"name": "list_dir", "description": "List a directory (repo-relative).",
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"], "additionalProperties": False}},
        {"name": "read_file", "description": "Read a repo-relative text file.",
         "input_schema": {"type": "object", "properties": {"path": {"type": "string"}},
                          "required": ["path"], "additionalProperties": False}},
        {"name": "write_file",
         "description": ("Write the FULL new contents of a repo-relative file. Only paths inside "
                         "the editable scope are allowed; anything else is rejected."),
         "input_schema": {"type": "object",
                          "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                          "required": ["path", "content"], "additionalProperties": False}},
        {"name": "run_checks",
         "description": ("Run the gate: py_compile every changed file (+ the configured check "
                         "command). Call before submit; a change that fails cannot be submitted."),
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
        {"name": "submit",
         "description": ("Finalize: request opening a PR with the given title + summary. The gate "
                         "is re-run first; if it fails, submission is refused and you must fix it."),
         "input_schema": {"type": "object",
                          "properties": {"title": {"type": "string"}, "summary": {"type": "string"}},
                          "required": ["title", "summary"], "additionalProperties": False}},
    ]


def _system_prompt(policy: ScopePolicy, check_command: str | None) -> str:
    return (
        "You are a careful senior engineer making a SMALL, focused improvement to a Python "
        "repository, working on an isolated branch. You will open a pull request for human review — "
        "you cannot merge, and you cannot run anything in production.\n\n"
        "HARD RULES (enforced by the tools, not just asked):\n"
        f"  - You may ONLY edit files under: {', '.join(policy.allow_prefixes)}\n"
        "  - You may NEVER touch secrets, .github, Docker, requirements, data, or model binaries.\n"
        f"  - At most {policy.max_files_changed} files may change.\n"
        "  - write_file takes the FULL new file contents (not a patch). Read a file before editing it.\n\n"
        "METHOD: 1) explore with list_dir/read_file to understand the code and match its style. "
        "2) make the minimal change that accomplishes the task. 3) call run_checks and FIX anything "
        "that fails" + (f" (the check command is: {check_command})" if check_command else "") + ". "
        "4) call submit with a clear PR title + summary (what changed and why). Keep the change "
        "tightly scoped; do not refactor unrelated code. Prefer readability and matching existing "
        "conventions over cleverness."
    )


# ---------------------------------------------------------------------------
# finalize — commit on the branch + open PR (or print instructions)
# ---------------------------------------------------------------------------
def _commit(wt: str, title: str, summary: str) -> str:
    _git(["add", "-A"], wt)
    msg = (f"{title}\n\n{summary}\n\n"
           "Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>")
    # Provide a fallback identity + no-gpg inline, so the commit works even where git has no
    # user.name/email configured (e.g. inside the airflow container) and signing isn't set up.
    res = subprocess.run(
        ["git", "-c", "commit.gpgsign=false",
         "-c", "user.name=agentic-code-loop", "-c", "user.email=agentic@local",
         "commit", "-m", msg],
        cwd=wt, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"commit failed: {res.stderr.strip() or res.stdout.strip()}")
    return _git(["rev-parse", "HEAD"], wt).stdout.strip()[:10]


def _parse_owner_repo(url: str) -> tuple[str | None, str | None]:
    """owner/repo from an https or ssh GitHub remote URL."""
    url = url.strip()
    path = url.split(":", 1)[1] if url.startswith("git@") else url.split("github.com/", 1)[-1]
    if path.endswith(".git"):
        path = path[:-4]
    parts = path.strip("/").split("/")
    return (parts[0], parts[1]) if len(parts) >= 2 else (None, None)


def _default_base() -> str:
    """The remote's default branch (PR base); falls back to 'main'."""
    r = _git(["symbolic-ref", "refs/remotes/origin/HEAD"], _REPO_ROOT)
    if r.returncode == 0 and r.stdout.strip():
        return r.stdout.strip().rsplit("/", 1)[-1]
    return "main"


def _create_pr_via_api(owner: str, repo: str, branch: str, title: str, body: str,
                       token: str) -> dict:
    """Push the branch with a tokenized remote, then POST the PR via the GitHub REST API.
    No `gh` needed. The token is never logged; on push failure we surface a redacted message."""
    push_url = f"https://x-access-token:{token}@github.com/{owner}/{repo}.git"
    push = _git(["push", push_url, f"{branch}:{branch}"], _REPO_ROOT)
    if push.returncode != 0:
        # Redact any credential that git might echo back before surfacing the error.
        err = push.stderr.replace(token, "***").replace(push_url, f"origin/{repo}")
        return {"opened": False, "reason": f"push failed: {err.strip()[:300]}", "branch": branch}
    payload = json.dumps({"title": title, "head": branch, "base": _default_base(),
                          "body": body}).encode()
    req = urllib.request.Request(
        f"https://api.github.com/repos/{owner}/{repo}/pulls", data=payload, method="POST",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                 "Content-Type": "application/json", "User-Agent": "agentic-code-loop"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return {"opened": True, "url": data.get("html_url"), "branch": branch}
    except Exception as exc:  # push succeeded; PR create failed (e.g. one already open on this head)
        detail = ""
        if hasattr(exc, "read"):
            try:
                detail = exc.read().decode()[:300]
            except Exception:
                pass
        return {"opened": False, "pushed": True, "branch": branch,
                "reason": f"pushed, but PR API failed: {type(exc).__name__} {detail}"}


def _open_pr(branch: str, title: str, body: str) -> dict:
    """Autonomously open a PR. Preferred: a GitHub token (GITHUB_TOKEN / GH_TOKEN) + an `origin`
    remote → tokenized push + REST PR (works headless in-container, no gh). Fallbacks: `gh` if
    authed; else return the manual push/PR commands. The loop pushes + opens — it never merges."""
    origin = _git(["remote", "get-url", "origin"], _REPO_ROOT)
    has_origin = origin.returncode == 0
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    if has_origin and token:
        owner, repo = _parse_owner_repo(origin.stdout)
        if owner and repo:
            return _create_pr_via_api(owner, repo, branch, title, body, token)

    gh_ok = bool(shutil.which("gh")) and subprocess.run(
        ["gh", "auth", "status"], capture_output=True, text=True).returncode == 0
    if has_origin and gh_ok:
        push = _git(["push", "-u", "origin", branch], _REPO_ROOT)
        if push.returncode != 0:
            return {"opened": False, "reason": f"push failed: {push.stderr.strip()}", "branch": branch}
        pr = subprocess.run(["gh", "pr", "create", "--head", branch, "--title", title,
                             "--body", body], cwd=_REPO_ROOT, capture_output=True, text=True)
        return {"opened": pr.returncode == 0, "url": pr.stdout.strip(),
                "error": pr.stderr.strip() or None, "branch": branch}

    return {"opened": False,
            "reason": "no GITHUB_TOKEN + origin (and no gh auth) — set a token to auto-open PRs",
            "branch": branch,
            "next_steps": [
                f"git push -u origin {branch}",
                f'gh pr create --head {branch} --title "{title}" --body "<summary>"',
            ]}


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------
def run_code_agent(task: str, *, model: str = DEFAULT_MODEL, max_rounds: int = _MAX_ROUNDS,
                   check_command: str | None = None, keep_worktree: bool = False) -> dict:
    """Run the bounded code-improvement loop for `task` and open a PR (or print PR commands).

    Returns a summary dict: {branch, files_changed, checks_ok, submitted, pr, commit, rounds,
    tokens_used, stop_reason}.
    """
    try:
        import anthropic
    except ImportError as exc:
        raise RuntimeError("the `anthropic` SDK is required; install it into the .venv") from exc
    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError(
            "set ANTHROPIC_API_KEY, or ANTHROPIC_AUTH_TOKEN (+ ANTHROPIC_BASE_URL) for a "
            "LiteLLM/proxy endpoint, to run the code agent")

    policy = default_policy()
    branch = f"agentic/code-{_slug(task)}-{int(time.time())}"
    wt = _setup_worktree(branch)
    ws = WorkspaceTools(wt, policy)
    client = anthropic.Anthropic()
    tool_defs = _tool_defs()

    initial = (
        f"TASK: {task}\n\nScope policy: {policy.describe()}\n\n"
        f"Editable files available:\n{_repo_tree(policy, wt)}\n\n"
        "Explore first, then make the minimal change, run_checks, and submit a PR."
    )
    messages = [{"role": "user", "content": initial}]
    start, tokens_used, rounds = time.monotonic(), 0, 0
    submitted, pr_meta, commit_sha, stop_reason = None, None, None, "completed"

    try:
        while True:
            if rounds >= max_rounds:
                stop_reason = "budget:max_rounds"; break
            if tokens_used >= _TOKEN_BUDGET:
                stop_reason = "budget:tokens"; break
            if time.monotonic() - start >= _WALL_CLOCK_S:
                stop_reason = "budget:wall_clock"; break

            try:
                resp = client.messages.create(
                    model=model, max_tokens=_MAX_TOKENS, tools=tool_defs,
                    system=_system_prompt(policy, check_command), messages=messages)
            except Exception as exc:
                stop_reason = f"llm_error:{type(exc).__name__}: {exc}"; break

            usage = getattr(resp, "usage", None)
            if usage is not None:
                tokens_used += int(getattr(usage, "input_tokens", 0) or 0)
                tokens_used += int(getattr(usage, "output_tokens", 0) or 0)
            messages.append({"role": "assistant", "content": resp.content})
            rounds += 1

            if resp.stop_reason != "tool_use":
                stop_reason = "model_end_turn"; break

            results, finalize = [], False
            for block in resp.content:
                if getattr(block, "type", None) != "tool_use":
                    continue
                name, args, tuid = block.name, dict(block.input or {}), block.id
                try:
                    if name == "list_dir":
                        out = ws.list_dir(args.get("path", "."))
                    elif name == "read_file":
                        out = ws.read_file(args["path"])
                    elif name == "write_file":
                        out = ws.write_file(args["path"], args["content"])
                    elif name == "run_checks":
                        out = ws.run_checks(check_command)
                    elif name == "submit":
                        gate = ws.run_checks(check_command)
                        if not gate["ok"]:
                            out = {"submitted": False, "reason": "checks FAILED — fix before submit",
                                   "checks": gate}
                        elif not ws.changed:
                            out = {"submitted": False, "reason": "no files changed yet"}
                        else:
                            submitted = {"title": args["title"], "summary": args["summary"]}
                            out = {"submitted": True, "files_changed": sorted(ws.changed)}
                            finalize = True
                    else:
                        out = {"error": f"unknown tool {name}"}
                except ScopeError as exc:
                    out = {"error": f"ScopeError: {exc}"}
                except Exception as exc:
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                results.append({"type": "tool_result", "tool_use_id": tuid,
                                "content": json.dumps(out, default=str)})
            messages.append({"role": "user", "content": results})
            if finalize:
                stop_reason = "submitted"; break

        # --- disposition -----------------------------------------------------------
        checks = ws.run_checks(check_command)
        summary = {
            "branch": branch, "task": task, "model": model,
            "files_changed": sorted(ws.changed), "checks_ok": checks["ok"],
            "rounds": rounds, "tokens_used": tokens_used, "stop_reason": stop_reason,
            "submitted": bool(submitted), "pr": None, "commit": None,
        }
        if submitted and checks["ok"] and ws.changed:
            commit_sha = _commit(wt, submitted["title"], submitted["summary"])
            body = (f"{submitted['summary']}\n\n---\n"
                    f"Task: {task}\nFiles changed: {', '.join(sorted(ws.changed))}\n"
                    f"Checks: py_compile"
                    + (f" + `{check_command}`" if check_command else "") + " passed.\n"
                    "🤖 Proposed by the autonomous code loop (agentic #4). Human review required.")
            pr_meta = _open_pr(branch, submitted["title"], body)
            summary.update({"commit": commit_sha, "pr": pr_meta, "pr_body": body})
        else:
            summary["note"] = ("no PR opened — " + (
                "checks failed" if not checks["ok"] else
                "nothing submitted / no changes"))
        return summary
    finally:
        if not keep_worktree:
            _teardown_worktree(wt)


def _print_summary(s: dict) -> None:
    print(f"\n=== code agent: {s['task']!r} ===")
    print(f"  branch={s['branch']}  model={s['model']}  stop={s['stop_reason']}  "
          f"rounds={s['rounds']}  tokens={s['tokens_used']}")
    print(f"  files_changed={s['files_changed']}  checks_ok={s['checks_ok']}  "
          f"submitted={s['submitted']}  commit={s.get('commit')}")
    pr = s.get("pr")
    if pr and pr.get("opened"):
        print(f"  ✅ PR opened: {pr.get('url')}")
    elif pr:
        print(f"  📦 committed to branch '{s['branch']}' — open the PR yourself:")
        for step in pr.get("next_steps", []):
            print(f"       {step}")
    else:
        print(f"  ⚠️  {s.get('note','no PR')}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Autonomous code-improvement agent -> PR (#4 code loop).")
    p.add_argument("task", help="what to improve (e.g. 'add a --limit flag to run_simulation')")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--max-rounds", type=int, default=_MAX_ROUNDS)
    p.add_argument("--check-command", default=os.environ.get("AGENTIC_CODE_CHECK"),
                   help="extra gate command run in the worktree (e.g. a test target)")
    p.add_argument("--keep-worktree", action="store_true",
                   help="don't remove the worktree afterwards (for inspection)")
    a = p.parse_args(argv)
    summary = run_code_agent(a.task, model=a.model, max_rounds=a.max_rounds,
                             check_command=a.check_command, keep_worktree=a.keep_worktree)
    _print_summary(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
