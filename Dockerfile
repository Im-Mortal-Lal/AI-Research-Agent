FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RESEARCH_AGENT_ROOT=/app \
    LLM_PROVIDER=openai \
    HITL_ENABLED=true \
    CHECKPOINT_BACKEND=sqlite \
    CHECKPOINT_PATH=/app/data/checkpoints.sqlite

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY data ./data
COPY eval ./eval
COPY docs ./docs

RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["uvicorn", "research_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
