# Python 3.13 to match requires-python
FROM python:3.13-slim

# System dependencies (ffmpeg required by pydub)
RUN apt-get update && apt-get install -y \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="/usr/local/bin" sh

WORKDIR /app

# --- Dependency layer (cached unless pyproject.toml or uv.lock change) ---
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

# --- Application layer ---
COPY . .

EXPOSE 80

RUN chmod +x startup.sh
CMD ["./startup.sh"]
