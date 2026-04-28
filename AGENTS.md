# AGENTS.md — AI Coding Agent Reference

Essential information for AI coding agents working on this project.

---

## Project Overview

> **Replace this section** with a description of what this project does.

| Tool | Role |
|---|---|
| [uv](https://docs.astral.sh/uv/) | Package manager & virtual environments |
| [just](https://just.systems/) | Task runner |
| [mypy](https://mypy.readthedocs.io/) | Static type checking |
| [pytest](https://docs.pytest.org/) | Testing |
| [loguru](https://loguru.readthedocs.io/) | Logging |

---

## Project Structure

```
app/                    # main package
tests/                  # pytest tests (mirror package structure)
main.py                 # CLI entrypoint
pyproject.toml          # project metadata & dependencies
Justfile                # task runner recipes
```

---

## Running Tests

```bash
just test
```

```bash
uv run pytest tests/test_core.py --verbose
```

After making changes, always run `just validate` to confirm lint and tests pass.

---

## Running Lints

```bash
just lint        # mypy
just validate    # lint + test (what CI runs)
```

---

## Dependencies

Edit `pyproject.toml`:

```toml
[project]
dependencies = [
    "loguru>=0.7.3",
]

[dependency-groups]
dev = [
    "pytest>=8.3.4",
]
```

After editing, run `uv sync` to update the virtual environment.

---

## Development Guidelines

- **All changes must be tested.** If you didn't add or update a test, you're not done.
- **ALWAYS attempt to add a test case for changed behaviour**, even for small fixes.
- **PREFER integration tests** over unit tests where practical.
- **PREFER running specific tests** over the entire suite when iterating.
- **ALWAYS run `just validate` before declaring a task done.**
- **NEVER call `pip` directly** — always `uv add`, `uv sync`, or `uv run`.
- **NEVER use `print` or stdlib `logging`** — use `from loguru import logger`.
- **NEVER use bare `except:`** — always catch a specific exception type.
- **PREFER `if x is not None:` and guard clauses** over nested conditionals.
- **PREFER top-level imports** — never import inside functions unless unavoidable.
- **AVOID shortening variable names** — use `version` not `ver`.
- **Annotate all public functions and methods** — mypy enforces this in CI.
- **Use `# type: ignore[specific-code]`** not bare `# type: ignore`.
- **Follow existing code style** — check neighbouring files before writing new ones.
