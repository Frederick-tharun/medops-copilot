FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim AS deps
WORKDIR /app
COPY pyproject.toml uv.lock ./
ARG EXTRA=""
RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=cache,target=/root/.cache/uv \
    UV_LINK_MODE=copy uv sync --locked --no-dev --extra server ${EXTRA:+--extra "$EXTRA"}

FROM python:3.12-slim
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MEDOPS_HOST=0.0.0.0 MEDOPS_PORT=5050 MEDOPS_DB=/records/review-notes.sqlite \
    HF_HUB_OFFLINE=1 MEDOPS_DEVICE=cpu
RUN useradd --create-home --uid 10001 desk && install -d -o desk -g desk /records
COPY --from=deps /app/.venv .venv
COPY app.py workflow.py ranking.py ./
COPY templates/desk.html templates/
COPY data/public.json data/
USER desk
EXPOSE 5050
HEALTHCHECK --interval=15s --timeout=4s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ['MEDOPS_PORT'] + '/healthz', timeout=3).close()"]
# One process owns the session secret and in-memory graph checkpoints.
CMD ["sh", "-c", "exec waitress-serve --listen=$MEDOPS_HOST:$MEDOPS_PORT --call app:create_app"]
