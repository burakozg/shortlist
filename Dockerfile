FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

# uv itself, not a pip install of it — the image ships pinned to a known uv
# release rather than whatever pip resolves that day.
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

# tini as PID 1. This process holds a SQLite connection with a WAL open; a
# SIGTERM that reaches it cleanly is the difference between a checkpoint and a
# recovery on next start.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- dependency layer --------------------------------------------------------
# `--frozen` is the point: uv.lock is the lockfile, and a resolve that would
# change it fails the build instead of quietly shipping different versions than
# were tested. Separated from the application layer so an app-only change does
# not invalidate Docker's dependency cache. --no-install-project because the
# source has not been copied yet.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-install-project --no-dev

# --- application layer -------------------------------------------------------
# config.yaml is baked in as the deployment default; the compose file also
# bind-mounts one over it, so the image is runnable on its own and the NAS copy
# is editable without a rebuild.
COPY shortlist ./shortlist
COPY config.yaml ./
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:${PATH}"

# Non-root, and it does not own its own code — the rootfs is read-only at
# runtime (docker-compose.nas.yml) and the only writable path is /data, which is
# bind-mounted.
RUN groupadd -g 10001 appuser && useradd -g appuser -u 10001 appuser \
    && mkdir -p /data && chown -R appuser:appuser /data
USER appuser

EXPOSE 8095

# Unauthenticated by design: this is what the deploy probe and Docker read, and
# a health endpoint that needs a credential reports "unhealthy" when the
# credential is the thing that broke. It answers 200 while degraded and names
# what is wrong in the body — see api/app.py::healthz.
# start-period is generous because this NAS is memory-tight: a recreate under
# load has been measured taking minutes, and a short grace period reports a
# container that is merely starting as unhealthy.
HEALTHCHECK --interval=60s --timeout=10s --start-period=300s --retries=3 \
    CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8095/healthz', timeout=8).status==200 else 1)"

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "shortlist"]
