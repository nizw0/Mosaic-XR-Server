FROM ubuntu:24.04@sha256:1e622c5f073b4f6bfad6632f2616c7f59ef256e96fe78bf6a595d1dc4376ac02

ENV DEBIAN_FRONTEND=noninteractive
ENV PATH="/root/.local/bin:$PATH"
ENV UV_HTTP_TIMEOUT=600
ENV PYTHONUNBUFFERED=1
ENV UV_LOG=debug

RUN apt-get update && apt-get install -y \
    curl git ffmpeg libsm6 libxext6

RUN curl -LsSf https://astral.sh/uv/install.sh | sh

WORKDIR /app
COPY . /app

RUN uv venv

CMD ["tail", "-f", "/dev/null"]

# RUN uv sync --locked --no-dev

# CMD ["uv", "run", "server.py", "--verbose"]
