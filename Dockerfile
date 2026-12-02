# Fully pinned, platform-independent environment for the replication package.
#
#   docker build -t sahel-signals .
#   docker run --rm -v "$PWD/outputs:/app/outputs" sahel-signals
#
# The image runs `python reproduce.py`; results appear in ./outputs.
FROM python:3.10.19-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.9.24 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-install-project --no-dev

COPY . .
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "reproduce.py"]
