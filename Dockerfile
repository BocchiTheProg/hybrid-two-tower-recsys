FROM python:3.14-slim

WORKDIR /app

# Install system dependencies required for FAISS and psycopg
RUN apt-get update && apt-get install -y libpq-dev gcc && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the source code, CSVs, and model weights
COPY main.py .
COPY ./src app/src
COPY ./data app/data

# Expose the API port
EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]