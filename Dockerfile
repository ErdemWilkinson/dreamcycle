FROM python:3.12-slim

# Create unprivileged user (no root access inside container)
RUN groupadd --gid 1000 dreamer \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin dreamer

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY experiments ./experiments
COPY SKILL.md ./

RUN pip install --no-cache-dir --no-compile . \
    && mkdir -p /workspace/data \
    && chown -R dreamer:dreamer /workspace /app

USER dreamer
ENV PYTHONUNBUFFERED=1
ENV DREAMCYCLE_DATA_DIR=/workspace/data

ENTRYPOINT ["dreamcycle"]
CMD ["cycle", "--domain", "math", "--rounds", "3"]
