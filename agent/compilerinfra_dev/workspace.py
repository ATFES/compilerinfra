"""Safe git worktree garbage collection for merged, clean linked worktrees."""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import subprocess
from typing import Any, Sequence


def _live_process_cwds() -> list[Path]:
    cwds: list[Path] = []
    if not os.path.isdir("/proc"):
        return cwds
    self_pid = os.getpid()
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == self_pid:
            continue
        try:
            target = Path(os.readlink(f"/proc/{name}/cwd")).resolve()
            cwds.append(target)
        except OSError:
            continue
    return cwds


def _discover_linked_worktrees(root: Path, *, max_depth: int = 4) -> list[Path]:
    found: set[Path] = set()
    root = root.resolve()
    dot_git = root / ".git"
    if dot_git.is_file():
        return [root]
    if dot_git.is_dir():
        proc = subprocess.run(
            ["git", "-C", str(root), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("worktree "):
                    wt = Path(line.split(" ", 1)[1].strip()).resolve()
                    if (wt / ".git").is_file():
                        found.add(wt)

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for entry in entries:
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.name in {".git", ".work", "__pycache__", ".pytest_cache", "node_modules", "build"}:
                continue
            marker = entry / ".git"
            if marker.is_file():
                found.add(entry.resolve())
                continue
            if marker.is_dir():
                continue
            _walk(entry, depth + 1)

    _walk(root, 1)
    return sorted(found)


def _matches_exclude(wt: Path, root: Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    try:
        rel = wt.relative_to(root).as_posix()
    except ValueError:
        rel = wt.as_posix()
    parts = rel.split("/")
    for pat in patterns:
        pat = pat.strip().strip("/")
        if not pat:
            continue
        if (
            rel == pat
            or rel.startswith(pat + "/")
            or pat in parts
            or fnmatch.fnmatch(rel, pat)
            or fnmatch.fnmatch(wt.as_posix(), pat)
        ):
            return True
    return False


def _git_common_dir(wt: Path) -> Path | None:
    proc = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    return Path(proc.stdout.strip()).resolve()


def _merged_into(wt: Path, target: str) -> str | None:
    candidates = [target]
    if target == "main":
        candidates.append("refs/heads/pre-public/main")
    for ref in candidates:
        verify = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "--verify", "--quiet", ref],
            capture_output=True,
            text=True,
        )
        if verify.returncode != 0:
            continue
        anc = subprocess.run(
            ["git", "-C", str(wt), "merge-base", "--is-ancestor", "HEAD", ref],
            capture_output=True,
            text=True,
        )
        if anc.returncode == 0:
            return ref
    return None


def _prune_empty_parents(path: Path, stop_at: Path) -> None:
    cur = path.parent
    stop_resolved = stop_at.resolve()
    while cur.resolve() != stop_resolved and stop_resolved in cur.resolve().parents:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def workspace_gc(
    root: str | Path,
    *,
    target: str = "main",
    exclude: Sequence[str] = (),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Remove clean linked git worktrees under `root` whose HEAD is already merged."""
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        raise FileNotFoundError(f"workspace root does not exist: {root_path}")
    live_cwds = _live_process_cwds()
    worktrees = _discover_linked_worktrees(root_path)
    removed: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    pruned_common_dirs: set[Path] = set()

    for wt in worktrees:
        try:
            rel_label = wt.relative_to(root_path).as_posix()
        except ValueError:
            rel_label = wt.as_posix()

        head_proc = subprocess.run(
            ["git", "-C", str(wt), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
        )
        branch_proc = subprocess.run(
            ["git", "-C", str(wt), "branch", "--show-current"],
            capture_output=True,
            text=True,
        )
        head = head_proc.stdout.strip() if head_proc.returncode == 0 else "unknown"
        branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else ""

        if _matches_exclude(wt, root_path, exclude):
            retained.append(
                {"worktree": rel_label, "path": str(wt), "branch": branch, "head": head, "reason": "excluded"}
            )
            continue

        if any(cwd == wt or wt in cwd.parents for cwd in live_cwds):
            retained.append(
                {"worktree": rel_label, "path": str(wt), "branch": branch, "head": head, "reason": "active_process"}
            )
            continue

        status_proc = subprocess.run(
            ["git", "-C", str(wt), "status", "--porcelain", "--untracked-files=all"],
            capture_output=True,
            text=True,
        )
        if status_proc.returncode != 0:
            retained.append(
                {
                    "worktree": rel_label,
                    "path": str(wt),
                    "branch": branch,
                    "head": head,
                    "reason": "git_status_error",
                    "detail": status_proc.stderr.strip(),
                }
            )
            continue

        changes = [line for line in status_proc.stdout.splitlines() if line.strip()]
        if changes:
            retained.append(
                {
                    "worktree": rel_label,
                    "path": str(wt),
                    "branch": branch,
                    "head": head,
                    "reason": "dirty",
                    "changes": changes,
                }
            )
            continue

        merged_ref = _merged_into(wt, target)
        if merged_ref is None:
            retained.append(
                {"worktree": rel_label, "path": str(wt), "branch": branch, "head": head, "reason": "unmerged"}
            )
            continue

        common_dir = _git_common_dir(wt)
        if common_dir is None:
            retained.append(
                {"worktree": rel_label, "path": str(wt), "branch": branch, "head": head, "reason": "missing_common_dir"}
            )
            continue

        entry = {
            "worktree": rel_label,
            "path": str(wt),
            "branch": branch,
            "head": head,
            "merged_into": merged_ref,
        }
        if dry_run:
            removed.append(entry)
            continue

        subprocess.run(["git", "-C", str(wt), "clean", "-fdX", "-q"], check=False, capture_output=True)
        rm_proc = subprocess.run(
            ["git", f"--git-dir={common_dir}", "worktree", "remove", str(wt)],
            capture_output=True,
            text=True,
        )
        if rm_proc.returncode != 0:
            retained.append(
                {
                    "worktree": rel_label,
                    "path": str(wt),
                    "branch": branch,
                    "head": head,
                    "reason": "remove_refused",
                    "detail": (rm_proc.stderr or rm_proc.stdout).strip(),
                }
            )
            continue

        pruned_common_dirs.add(common_dir)
        if branch and branch != target and merged_ref == target:
            subprocess.run(
                ["git", f"--git-dir={common_dir}", "branch", "-d", branch],
                check=False,
                capture_output=True,
            )
        _prune_empty_parents(wt, root_path)
        removed.append(entry)

    if not dry_run:
        for common_dir in sorted(pruned_common_dirs):
            subprocess.run(["git", f"--git-dir={common_dir}", "worktree", "prune"], check=False, capture_output=True)

    return {
        "root": str(root_path),
        "target": target,
        "dry_run": dry_run,
        "removed_count": len(removed),
        "retained_count": len(retained),
        "removed": removed,
        "retained": retained,
    }
