FROM python:3.12-slim

# Create a non-root user and group
RUN groupadd -r appuser && useradd -r -g appuser -m appuser

WORKDIR /app

# Install system dependencies required for FAISS and psycopg
RUN apt-get update && apt-get install -y libpq-dev gcc && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .

# Install all requirements (PyTorch - only CPU)
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# Copy the source code, CSVs, and model weights
COPY main.py .
COPY ./src ./src
COPY ./data ./data
COPY ./tests ./tests

ENV HF_HOME=/app/.cache
RUN mkdir -p /app/.cache && chown -R appuser:appuser /app

# Switch to the non-root user
USER appuser

# Expose the API port
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]