"""CLI for logic-chain coordination swarm."""

from __future__ import annotations

import argparse
import os
import sys


def cmd_standup(args: argparse.Namespace) -> None:
    """Run the coordination engine and print a standup digest."""
    from .coordination import CoordinationEngine

    engine = CoordinationEngine(
        repo_path=args.repo,
        backend=args.backend,
        model=args.model,
        api_key=args.api_key or os.environ.get("OPENROUTER_API_KEY"),
    )

    digest = engine.run(max_commits=args.max_commits, since=args.since)

    print(f"\n{'=' * 60}")
    print(f"  Standup Digest  ({digest.commit_count} commits, model: {digest.model})")
    print(f"{'=' * 60}\n")
    print(digest.digest)
    print()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="logic-chain",
        description="Logic Chain: causal inference + coordination swarm",
    )
    subparsers = parser.add_subparsers(dest="command")

    # standup command
    sp = subparsers.add_parser("standup", help="Generate a team standup digest from git history")
    sp.add_argument("--repo", default=".", help="Path to git repo (default: current directory)")
    sp.add_argument("--backend", default="ollama", choices=["ollama", "openrouter"],
                    help="LLM backend (default: ollama)")
    sp.add_argument("--model", default=None, help="Model name (default: auto per backend)")
    sp.add_argument("--api-key", default=None, help="API key for openrouter")
    sp.add_argument("--max-commits", type=int, default=20, help="Max commits to analyze (default: 20)")
    sp.add_argument("--since", default="7 days ago", help="Only commits since (default: '7 days ago')")
    sp.set_defaults(func=cmd_standup)

    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
