"""Git log parser for coordination swarm."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass


@dataclass
class Commit:
    """A single git commit."""
    sha: str
    author: str
    date: str
    message: str

    def format(self) -> str:
        return f"[{self.sha}] {self.author} ({self.date}): {self.message}"


def get_recent_commits(
    repo_path: str = ".",
    max_count: int = 20,
    since: str | None = None,
) -> list[Commit]:
    """Parse git log from the given repo path.

    Args:
        repo_path: Path to the git repository.
        max_count: Maximum number of commits to return.
        since: Only commits after this date (e.g. "24 hours ago", "2024-01-01").

    Returns:
        List of Commit objects, most recent first.
    """
    # Use %x1f (unit separator) and %x1e (record separator) for safe parsing
    fmt = "%h%x1f%an%x1f%ai%x1f%s%x1e"
    cmd = ["git", "-C", repo_path, "log", f"--max-count={max_count}", f"--format={fmt}"]

    if since:
        cmd.append(f"--since={since}")

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if result.returncode != 0:
        raise RuntimeError(f"git log failed: {result.stderr.strip()}")

    commits = []
    for record in result.stdout.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f")
        if len(parts) < 4:
            continue
        commits.append(Commit(
            sha=parts[0],
            author=parts[1],
            date=parts[2],
            message=parts[3],
        ))

    return commits
