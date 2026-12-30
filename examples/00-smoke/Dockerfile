FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY run.py /app/run.py

ENTRYPOINT ["python3", "/app/run.py"]
