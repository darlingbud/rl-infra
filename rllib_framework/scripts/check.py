"""Run the same project checks locally and in CI, independently of cwd."""

import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Reject nested project directories, then run lint, format and tests."""
    if (PROJECT / PROJECT.name).exists():
        raise SystemExit(
            f"Unexpected nested project directory: {PROJECT / PROJECT.name}"
        )
    commands = (
        ["ruff", "check", "src", "tests", "scripts"],
        ["black", "--check", "src", "tests", "scripts"],
        ["pytest", "tests", "-q"],
    )
    for command in commands:
        subprocess.run([sys.executable, "-m", *command], cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
