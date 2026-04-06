"""Coordination engine: synthesize git history into a team standup digest."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field

from .git_watcher import Commit, get_recent_commits


STANDUP_PROMPT = """\
You are a team coordination agent. Below is the recent git commit history \
for this project. Synthesize it into a concise standup digest.

Format your response as:

## Team Standup Digest

### What happened
- Bullet points summarizing the key changes grouped by theme/area

### Active workstreams
- What areas are being actively worked on

### Potential coordination points
- Any areas where work might overlap or where team members should sync

Commits:
{commits}
"""


@dataclass
class StandupDigest:
    """Result of a coordination synthesis."""
    digest: str
    commit_count: int
    model: str


class CoordinationEngine:
    """Reads git history and synthesizes a team standup digest via LLM.

    Supports two LLM backends:
    - ollama (local, default): Uses ollama CLI
    - openrouter (cloud): Uses curl to OpenRouter API

    Args:
        repo_path: Path to the git repository.
        backend: LLM backend ("ollama" or "openrouter").
        model: Model name. Defaults to "llama3" for ollama, "anthropic/claude-3.5-sonnet" for openrouter.
        api_key: API key for openrouter backend.
    """

    def __init__(
        self,
        repo_path: str = ".",
        backend: str = "ollama",
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.repo_path = repo_path
        self.backend = backend
        self.model = model or self._default_model()
        self.api_key = api_key

    def _default_model(self) -> str:
        if self.backend == "openrouter":
            return "anthropic/claude-3.5-sonnet"
        return "llama3"

    def run(
        self,
        max_commits: int = 20,
        since: str | None = "7 days ago",
    ) -> StandupDigest:
        """Run the coordination engine.

        1. Fetch recent commits from git
        2. Format them into a prompt
        3. Send to LLM for synthesis
        4. Return the digest
        """
        commits = get_recent_commits(
            repo_path=self.repo_path,
            max_count=max_commits,
            since=since,
        )

        if not commits:
            return StandupDigest(
                digest="No commits found in the specified time range.",
                commit_count=0,
                model=self.model,
            )

        prompt = self._build_prompt(commits)
        digest = self._call_llm(prompt)

        return StandupDigest(
            digest=digest,
            commit_count=len(commits),
            model=self.model,
        )

    def _build_prompt(self, commits: list[Commit]) -> str:
        commit_text = "\n".join(c.format() for c in commits)
        return STANDUP_PROMPT.format(commits=commit_text)

    def _call_llm(self, prompt: str) -> str:
        if self.backend == "ollama":
            return self._call_ollama(prompt)
        elif self.backend == "openrouter":
            return self._call_openrouter(prompt)
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

    def _call_ollama(self, prompt: str) -> str:
        """Call local Ollama instance."""
        payload = json.dumps({"model": self.model, "prompt": prompt, "stream": False})
        result = subprocess.run(
            ["curl", "-s", "http://localhost:11434/api/generate", "-d", payload],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Ollama call failed: {result.stderr.strip()}")

        try:
            data = json.loads(result.stdout)
            return data.get("response", result.stdout)
        except json.JSONDecodeError:
            return result.stdout

    def _call_openrouter(self, prompt: str) -> str:
        """Call OpenRouter API."""
        if not self.api_key:
            raise ValueError("api_key required for openrouter backend")

        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        })
        result = subprocess.run(
            [
                "curl", "-s", "https://openrouter.ai/api/v1/chat/completions",
                "-H", f"Authorization: Bearer {self.api_key}",
                "-H", "Content-Type: application/json",
                "-d", payload,
            ],
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError(f"OpenRouter call failed: {result.stderr.strip()}")

        try:
            data = json.loads(result.stdout)
            return data["choices"][0]["message"]["content"]
        except (json.JSONDecodeError, KeyError, IndexError):
            return result.stdout
