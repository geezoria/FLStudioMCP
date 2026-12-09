# Minimal stdio MCP container for registry builds and automated tool introspection
# (e.g. Glama). Live FL Studio control runs natively on Windows or macOS where
# FL Studio and the local bridge files live.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
COPY fl_bridge/ ./fl_bridge/

RUN pip install --no-cache-dir . \
    && useradd -m -u 1000 mcp \
    && chown -R mcp:mcp /app

USER mcp

ENV PYTHONUNBUFFERED=1
ENV FLMCP_TOOLSETS=compact

CMD ["flmcp"]
