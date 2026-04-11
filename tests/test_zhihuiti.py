"""Tests for the coordination swarm (zhihuiti) module."""

import json
import subprocess
from unittest.mock import patch, MagicMock

import pytest

from logic_chain.zhihuiti.git_watcher import Commit, get_recent_commits
from logic_chain.zhihuiti.coordination import CoordinationEngine, STANDUP_PROMPT
from logic_chain.zhihuiti.cli import main


# ── git_watcher tests ─────────────────────────────────────────────────────


class TestCommit:

    def test_format(self):
        c = Commit(sha="abc1234", author="Alice", date="2026-04-06", message="Fix bug")
        assert c.format() == "[abc1234] Alice (2026-04-06): Fix bug"


class TestGetRecentCommits:

    def test_parses_git_log(self):
        """get_recent_commits parses real git log from this repo."""
        commits = get_recent_commits(repo_path=".", max_count=5)
        assert len(commits) > 0
        assert all(isinstance(c, Commit) for c in commits)
        assert all(c.sha for c in commits)
        assert all(c.author for c in commits)
        assert all(c.message for c in commits)

    def test_max_count_limits(self):
        commits = get_recent_commits(repo_path=".", max_count=2)
        assert len(commits) <= 2

    def test_invalid_repo_raises(self):
        with pytest.raises(RuntimeError, match="git log failed"):
            get_recent_commits(repo_path="/nonexistent/path")

    def test_since_filter(self):
        # Should not crash with a since filter
        commits = get_recent_commits(repo_path=".", max_count=10, since="30 days ago")
        assert isinstance(commits, list)

    @patch("logic_chain.zhihuiti.git_watcher.subprocess.run")
    def test_parses_separator_format(self, mock_run):
        """Verify parsing of the custom separator format."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="abc1234\x1fAlice\x1f2026-04-06\x1fFirst commit\x1e"
                   "def5678\x1fBob\x1f2026-04-05\x1fSecond commit\x1e",
        )
        commits = get_recent_commits()
        assert len(commits) == 2
        assert commits[0].sha == "abc1234"
        assert commits[0].author == "Alice"
        assert commits[1].sha == "def5678"
        assert commits[1].author == "Bob"


# ── CoordinationEngine tests ───────────────────────────────────────────


class TestCoordinationEngine:

    def test_default_model_ollama(self):
        engine = CoordinationEngine(backend="ollama")
        assert engine.model == "llama3"

    def test_default_model_openrouter(self):
        engine = CoordinationEngine(backend="openrouter")
        assert engine.model == "anthropic/claude-3.5-sonnet"

    def test_custom_model(self):
        engine = CoordinationEngine(model="gpt-4")
        assert engine.model == "gpt-4"

    def test_build_prompt(self):
        engine = CoordinationEngine()
        commits = [
            Commit(sha="abc", author="Alice", date="2026-04-06", message="Add feature"),
            Commit(sha="def", author="Bob", date="2026-04-05", message="Fix bug"),
        ]
        prompt = engine._build_prompt(commits)
        assert "[abc] Alice" in prompt
        assert "[def] Bob" in prompt
        assert "standup" in prompt.lower()

    def test_run_no_commits(self):
        """When no commits found, return a helpful message."""
        with patch.object(CoordinationEngine, "_build_prompt") as mock_prompt:
            engine = CoordinationEngine()
            with patch("logic_chain.zhihuiti.coordination.get_recent_commits", return_value=[]):
                digest = engine.run(since="1 second ago")
            assert digest.commit_count == 0
            assert "No commits" in digest.digest
            mock_prompt.assert_not_called()

    @patch("logic_chain.zhihuiti.coordination.subprocess.run")
    def test_run_with_ollama(self, mock_subprocess):
        """Test full run with mocked ollama."""
        # Mock git log
        git_output = "abc1234\x1fAlice\x1f2026-04-06\x1fAdd feature\x1e"
        llm_response = json.dumps({"response": "## Team Standup Digest\n\n- Alice added a feature"})

        mock_subprocess.side_effect = [
            # First call: git log
            MagicMock(returncode=0, stdout=git_output),
            # Second call: ollama
            MagicMock(returncode=0, stdout=llm_response),
        ]

        with patch("logic_chain.zhihuiti.git_watcher.subprocess.run",
                    return_value=MagicMock(returncode=0, stdout=git_output)):
            engine = CoordinationEngine(backend="ollama")
            with patch.object(engine, "_call_llm", return_value="## Team Standup Digest\n\n- Alice added a feature"):
                digest = engine.run()

        assert digest.commit_count == 1
        assert "Alice" in digest.digest or "feature" in digest.digest
        assert digest.model == "llama3"

    def test_openrouter_requires_api_key(self):
        engine = CoordinationEngine(backend="openrouter")
        with pytest.raises(ValueError, match="api_key required"):
            engine._call_openrouter("test prompt")

    def test_unknown_backend_raises(self):
        engine = CoordinationEngine(backend="unknown")
        with pytest.raises(ValueError, match="Unknown backend"):
            engine._call_llm("test")


# ── CLI tests ───────────────────────────────────────────────────────────


class TestCLI:

    def test_no_command_exits(self):
        with pytest.raises(SystemExit):
            main([])

    def test_help_exits(self):
        with pytest.raises(SystemExit):
            main(["--help"])

    def test_standup_help(self):
        with pytest.raises(SystemExit):
            main(["standup", "--help"])

    def test_standup_runs(self, capsys):
        from logic_chain.zhihuiti.coordination import StandupDigest

        mock_digest = StandupDigest(
            digest="## Digest\n- stuff happened",
            commit_count=5,
            model="llama3",
        )
        with patch("logic_chain.zhihuiti.coordination.CoordinationEngine") as MockEngine:
            MockEngine.return_value.run.return_value = mock_digest
            # Patch the lazy import inside cmd_standup
            with patch.dict("sys.modules", {}):
                main(["standup", "--repo", ".", "--backend", "ollama"])

        captured = capsys.readouterr()
        assert "Standup Digest" in captured.out
        assert "5 commits" in captured.out
        assert "stuff happened" in captured.out
