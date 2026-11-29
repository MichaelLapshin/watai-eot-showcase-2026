FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

# Single worker on purpose: the dummy-load state in app.py lives in process
# memory, so multiple workers would each see a different state. Threads handle
# the concurrent SSE streams. The timeout only applies to worker heartbeats
# (gthread), not to individual streaming responses.
CMD ["gunicorn", "app:app", \
     "--bind", "0.0.0.0:8080", \
     "--workers", "1", \
     "--threads", "64", \
     "--timeout", "300", \
     "--graceful-timeout", "10", \
     "--access-logfile", "-"]
