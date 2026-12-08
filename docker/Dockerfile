# Application image: the churnlab package, CLI and API.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Dependencies first (cached layer). The `dl` (PyTorch) and `spark` extras are left out of the serving image.
RUN uv sync --locked --no-install-project --extra serve --extra llm --no-dev
COPY src ./src
COPY sql ./sql
COPY configs ./configs
COPY docs/playbook ./docs/playbook
RUN uv sync --locked --extra serve --extra llm --no-dev

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "churnlab.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
