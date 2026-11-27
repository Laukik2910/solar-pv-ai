# Build from the PROJECT ROOT:  docker build -f backend/Dockerfile -t solarpv-backend .
FROM python:3.12-slim
WORKDIR /srv
COPY requirements.txt ./requirements-ai.txt
COPY backend/requirements.txt ./requirements-backend.txt
RUN pip install --no-cache-dir -r requirements-ai.txt -r requirements-backend.txt
COPY config ./config
COPY src ./src
COPY models ./models
COPY backend ./backend
WORKDIR /srv/backend
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
