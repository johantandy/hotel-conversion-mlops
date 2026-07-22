"""
config.py — scope policy for the autonomous code-improvement agent (Deliverable #4, code loop).

The single most important safety object: what the agent may READ, may EDIT, and may NEVER touch.
Enforced in the tools (tools.py), not in the prompt — so a misbehaving or jailbroken model still
cannot write outside the fence. Design: archive/AUTONOMOUS_LOOP.md ("models AND codebase, propose
PRs, human-approval-for-everything"); the PR is the approval gate.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

# Directories/files the agent MAY edit (repo-root-relative prefixes). Deliberately narrow: the
# Python deliverable code, not infra/data/given artifacts. Override via AGENTIC_CODE_ALLOW (comma-sep).
_DEFAULT_ALLOW = ("monitoring/", "orchestration/")

# NEVER writable or readable, even if nested under an allowed prefix — secrets, VCS/CI internals,
# infra, dependency pins, data, and model binaries. A substring match anywhere in the path denies it.
_DENY_SUBSTRINGS = (
    ".git/", ".github/", ".env", "secret", "credential", "token", "password",
    "docker-compose", "dockerfile", "requirements", "candidate_data/",
    ".pkl", ".onnx", "id_rsa", ".pem",
)


@dataclass(frozen=True)
class ScopePolicy:
    """Path allow/deny + resource caps. is_editable() gates writes; is_readable() gates reads."""
    allow_prefixes: tuple[str, ...] = _DEFAULT_ALLOW
    deny_substrings: tuple[str, ...] = _DENY_SUBSTRINGS
    max_file_bytes: int = 200_000          # refuse to read/write absurdly large files
    max_files_changed: int = 12            # cap the blast radius of one PR
    max_write_bytes: int = 100_000         # cap a single write

    @staticmethod
    def _norm(relpath: str) -> str:
        # Normalize to a repo-relative, forward-slash path; reject traversal/absolute escapes.
        p = os.path.normpath(relpath).replace(os.sep, "/")
        return p.lstrip("/")

    def _denied(self, rel: str) -> bool:
        low = rel.lower()
        if rel.startswith("..") or "/../" in rel or rel == "..":
            return True
        return any(tok in low for tok in self.deny_substrings)

    def is_readable(self, relpath: str) -> bool:
        """Readable = anywhere in the repo EXCEPT denied secrets/binaries (broad, for context)."""
        rel = self._norm(relpath)
        return not self._denied(rel)

    def is_editable(self, relpath: str) -> bool:
        """Editable = under an allow-prefix AND not denied (narrow, enforced on every write)."""
        rel = self._norm(relpath)
        if self._denied(rel):
            return False
        return any(rel == p.rstrip("/") or rel.startswith(p) for p in self.allow_prefixes)

    def describe(self) -> str:
        return (f"editable: {', '.join(self.allow_prefixes)} | "
                f"never: {', '.join(self.deny_substrings)} | "
                f"max {self.max_files_changed} files/PR, {self.max_write_bytes} bytes/write")


def default_policy() -> ScopePolicy:
    """Build the policy, honoring AGENTIC_CODE_ALLOW (comma-separated repo-relative prefixes)."""
    env_allow = os.environ.get("AGENTIC_CODE_ALLOW")
    if env_allow:
        prefixes = tuple(s.strip() for s in env_allow.split(",") if s.strip())
        return ScopePolicy(allow_prefixes=prefixes)
    return ScopePolicy()
