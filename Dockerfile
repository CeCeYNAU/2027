FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY README.md ./
RUN pip install --no-cache-dir -e .

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "mushroom_ai.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
