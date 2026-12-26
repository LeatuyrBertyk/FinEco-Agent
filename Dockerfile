# FinEco Agent — Production Cloud Container (Hugging Face Spaces, Render, Railway, Fly.io)
# Includes Python 3.11, Typst CLI, Pandoc, Graphviz, and Vietnamese-capable academic fonts.
FROM python:3.11-slim

ARG TYPST_VERSION=0.13.1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=7860 \
    USE_9ROUTER_FOR_PROSE=false \
    CORS_ORIGINS=https://leatuyrbertyk.github.io,http://localhost:4321,http://127.0.0.1:4321,http://localhost:8000,http://127.0.0.1:8000 \
    WORKSPACES_DIR=/app/data/workspaces \
    RUNS_DIR=/app/data/runs \
    DATABASE_PATH=/app/data/workspaces/scholar_agent.db \
    SECRETS_DIR=/app/data/secrets

# Install Pandoc, Graphviz, and Vietnamese-compatible fonts for Typst PDF compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    xz-utils \
    pandoc \
    graphviz \
    fonts-dejavu-core \
    fonts-liberation \
    fonts-noto-core \
    && rm -rf /var/lib/apt/lists/*

# Install official Typst CLI binary (auto-detects x86_64 / aarch64)
RUN ARCH="$(uname -m)" \
    && if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then \
         TYPST_TARGET="aarch64-unknown-linux-musl"; \
       else \
         TYPST_TARGET="x86_64-unknown-linux-musl"; \
       fi \
    && curl -fsSL "https://github.com/typst/typst/releases/download/v${TYPST_VERSION}/typst-${TYPST_TARGET}.tar.xz" \
       -o /tmp/typst.tar.xz \
    && tar -xJf /tmp/typst.tar.xz -C /tmp \
    && install -m 0755 "/tmp/typst-${TYPST_TARGET}/typst" /usr/local/bin/typst \
    && rm -rf /tmp/typst.tar.xz "/tmp/typst-${TYPST_TARGET}" \
    && typst --version

# Create non-root user (uid 1000 — required by Hugging Face Spaces Docker runtime)
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install Python package dependencies first for better Docker layer caching
COPY pyproject.toml README.md AGENTS.md mcp_server.py ./
COPY app ./app
COPY evals ./evals
COPY skills ./skills
COPY templates ./templates
COPY static ./static

RUN pip install --upgrade pip && pip install .

# Prepare writable runtime directories for workspaces, SQLite DB, traces, and learned skills
RUN mkdir -p /app/data/workspaces /app/data/runs /app/data/secrets /app/skills/learned \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '7860'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=5)"

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers --forwarded-allow-ips='*' --no-access-log"]
