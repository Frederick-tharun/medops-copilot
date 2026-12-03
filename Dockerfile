FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM python:3.12-slim
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY app.py workflow.py ranking.py ./
COPY templates templates
COPY data data
RUN useradd --create-home desk && mkdir /records && chown desk /records
USER desk
ENV MEDOPS_HOST=0.0.0.0 MEDOPS_DB=/records/review-notes.sqlite
EXPOSE 5050
CMD ["/app/.venv/bin/python", "app.py"]
