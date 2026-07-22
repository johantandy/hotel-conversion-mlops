# model-sync — Python bridge (CONTRACTS.md §6).
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY sync.py ./
# Run as a non-root user. The mounted model_repository volume must be writable by this
# uid (see docker-compose.yml volume ownership / `user:` override for local dev).
RUN useradd -u 10001 -m app
USER 10001
EXPOSE 9000
# Default: run the internal HTTP API (CONTRACTS.md §6.1). The same image also serves the
# one-shot CLI, e.g. `python sync.py sync-champion|sync-challenger|promote|rollback`.
CMD ["python", "sync.py", "serve"]
