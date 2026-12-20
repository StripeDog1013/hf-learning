FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# ローカルと同じ依存関係と共通パッケージを使う。
ARG TORCH_GROUP=cpu
COPY pyproject.toml uv.lock ./
COPY src/hf_learning ./src/hf_learning
RUN uv sync --locked --no-cache --extra mlops --no-default-groups --group "$TORCH_GROUP"

COPY 14_mlops/src/*.py ./src/

EXPOSE 8000

CMD ["uvicorn", "--app-dir", "src", "inference_api:app", "--host", "0.0.0.0", "--port", "8000"]
