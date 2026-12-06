FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml Makefile ./
COPY policies/ ./policies/
COPY src/ ./src/
COPY tests/ ./tests/

RUN python -m unittest discover -s tests -v

CMD ["python", "-m", "voice_audit", "run", "--calls", "10000", "--workers", "1"]
