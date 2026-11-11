# One image for api, voice workers and the reaper; the command differs per service.
FROM docker.io/library/python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY callqa callqa
COPY core core
COPY apps apps
COPY packs packs
# pyproject has no extras for the voice runtime yet; see the change's report.
RUN pip install --no-cache-dir . "pipecat-ai[websocket,silero]" "redis>=5" "psycopg[binary,pool]>=3.2"
USER 1000
