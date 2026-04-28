set dotenv-load := false

test:
    uv run pytest

lint:
    uv run ruff check .
    uv run mypy main.py

validate: lint test
