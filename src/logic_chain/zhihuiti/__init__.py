"""Coordination swarm: zhihuiti integration."""

from .git_watcher import Commit, get_recent_commits
from .coordination import CoordinationEngine

__all__ = ["Commit", "get_recent_commits", "CoordinationEngine"]
