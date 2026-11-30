FROM python:3.11-slim

WORKDIR /app

# System deps for scipy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY eeg_processor.py .
COPY injector.py .

EXPOSE 5000

CMD ["python", "injector.py"]