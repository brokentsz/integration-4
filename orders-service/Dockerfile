FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

# orders-api needs only the "orders" group; the worker additionally needs
# "ml" + "monitoring" for the drift job (set via build args in compose).
ARG UV_GROUPS="--group orders"

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-default-groups ${UV_GROUPS}

COPY orders-service/app ./app

ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
