FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY pipeline/ ./pipeline/
# --no-access-log: health probes drown the IN/OUT/OUTCOME lines that matter.
CMD ["sh", "-c", "uvicorn pipeline.server:app --host 0.0.0.0 --port ${PORT:-18795} --no-access-log"]
