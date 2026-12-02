"""Run the same project checks locally and in CI, independently of cwd."""

import ast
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
    banned_calls = {"_assert_async", "_assert_async_"}
    for source in (PROJECT / "src").rglob("*.py"):
        tree = ast.parse(source.read_text(), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in banned_calls:
                raise SystemExit(
                    f"{source}:{node.lineno}: asynchronous device assertions are "
                    "not recoverable input validation"
                )
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in banned_calls:
                        raise SystemExit(
                            f"{source}:{node.lineno}: asynchronous assertion import forbidden"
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
