# Training service: dataset + training code + statistics + Optuna search.
# Run on demand: docker compose run --rm trainer
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MPLBACKEND=Agg

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-default-groups --group ml --group train

COPY training_service/app ./app
COPY training_service/data ./data

ENV PATH="/app/.venv/bin:$PATH"

CMD ["python", "-m", "app.train"]
