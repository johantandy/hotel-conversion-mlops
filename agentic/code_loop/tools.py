"""
tools.py — the sandboxed tools the code agent may call, all rooted at an isolated git worktree.

Every read/write is checked against the ScopePolicy (config.py) HERE, so the fence holds regardless
of what the model asks for. Writes are confined to the allowlist; the whole thing runs inside a
throwaway worktree so the user's working tree and `main` are never touched. run_checks() is the gate:
a change that doesn't `py_compile` (plus an optional command) can't be finalized into a PR.
"""
from __future__ import annotations

import os
import subprocess
import sys

from config import ScopePolicy


class ScopeError(Exception):
    """Raised when a tool call would touch a path outside the policy fence."""


class WorkspaceTools:
    """File + check tools bound to a worktree root and a ScopePolicy. Tracks changed files so the
    agent (and the PR) has an accurate blast-radius, and enforces the max-files cap."""

    def __init__(self, root: str, policy: ScopePolicy):
        self.root = os.path.abspath(root)
        self.policy = policy
        self.changed: set[str] = set()

    # --- path safety ------------------------------------------------------------------
    def _abs(self, relpath: str) -> str:
        rel = ScopePolicy._norm(relpath)
        target = os.path.abspath(os.path.join(self.root, rel))
        # Physically confine to the worktree root (defense in depth vs. traversal).
        if os.path.commonpath([target, self.root]) != self.root:
            raise ScopeError(f"path escapes the worktree: {relpath}")
        return target

    # --- read tools -------------------------------------------------------------------
    def list_dir(self, relpath: str = ".") -> dict:
        if not self.policy.is_readable(relpath):
            raise ScopeError(f"not readable (policy): {relpath}")
        base = self._abs(relpath)
        if not os.path.isdir(base):
            return {"path": relpath, "error": "not a directory"}
        entries = []
        for name in sorted(os.listdir(base)):
            full = os.path.join(base, name)
            rel = os.path.relpath(full, self.root).replace(os.sep, "/")
            if not self.policy.is_readable(rel):
                continue
            entries.append(name + ("/" if os.path.isdir(full) else ""))
        return {"path": relpath, "entries": entries}

    def read_file(self, relpath: str) -> dict:
        if not self.policy.is_readable(relpath):
            raise ScopeError(f"not readable (policy): {relpath}")
        target = self._abs(relpath)
        if not os.path.isfile(target):
            return {"path": relpath, "error": "not a file"}
        size = os.path.getsize(target)
        if size > self.policy.max_file_bytes:
            return {"path": relpath, "error": f"too large ({size} bytes)"}
        with open(target, "r", encoding="utf-8", errors="replace") as fh:
            content = fh.read()
        return {"path": relpath, "content": content, "lines": content.count("\n") + 1}

    # --- write tool (fenced) ----------------------------------------------------------
    def write_file(self, relpath: str, content: str) -> dict:
        rel = ScopePolicy._norm(relpath)
        if not self.policy.is_editable(rel):
            raise ScopeError(
                f"NOT EDITABLE (policy): {relpath}. Editable prefixes: "
                f"{', '.join(self.policy.allow_prefixes)}")
        if len(content.encode("utf-8")) > self.policy.max_write_bytes:
            raise ScopeError(f"write too large (> {self.policy.max_write_bytes} bytes)")
        prospective = self.changed | {rel}
        if len(prospective) > self.policy.max_files_changed:
            raise ScopeError(
                f"would exceed max_files_changed={self.policy.max_files_changed} "
                f"(already touched {sorted(self.changed)})")
        target = self._abs(rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(content)
        self.changed.add(rel)
        return {"path": rel, "written_bytes": len(content.encode("utf-8")),
                "files_changed": sorted(self.changed)}

    # --- checks gate ------------------------------------------------------------------
    def run_checks(self, command: str | None = None) -> dict:
        """MANDATORY gate before a PR. py_compile every changed .py file; then, if given, run an
        extra shell command (e.g. a test target) in the worktree. Returns {ok, steps:[...]}"""
        steps = []
        py_changed = [f for f in sorted(self.changed) if f.endswith(".py")]
        if py_changed:
            proc = subprocess.run(
                [sys.executable, "-m", "py_compile", *py_changed],
                cwd=self.root, capture_output=True, text=True)
            steps.append({"step": "py_compile", "files": py_changed,
                          "ok": proc.returncode == 0,
                          "output": (proc.stderr or proc.stdout)[-4000:]})
        if command:
            proc = subprocess.run(command, cwd=self.root, shell=True,
                                  capture_output=True, text=True, timeout=600)
            steps.append({"step": "command", "command": command,
                          "ok": proc.returncode == 0,
                          "output": (proc.stdout + proc.stderr)[-4000:]})
        ok = all(s["ok"] for s in steps) if steps else True
        return {"ok": ok, "steps": steps, "note": "no changes to check" if not steps else ""}

    def get_diff(self) -> dict:
        """Unified diff of everything the agent changed in the worktree (for the PR body)."""
        proc = subprocess.run(["git", "diff", "--", *sorted(self.changed)] if self.changed
                              else ["git", "diff"], cwd=self.root, capture_output=True, text=True)
        return {"diff": proc.stdout[-16000:], "files_changed": sorted(self.changed)}
