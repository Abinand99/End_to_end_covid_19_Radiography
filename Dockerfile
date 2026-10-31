# CPU inference image for the REST API.
#   docker build -t covid-xray-api .
#   docker run -p 8000:8000 -v "$(pwd)/models:/app/models:ro" covid-xray-api
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    CONFIG_PATH=/app/configs/config.yaml \
    MODEL_PATH=/app/models/best_model.pth \
    DEVICE=cpu

WORKDIR /app

# CPU-only PyTorch keeps the image small; the rest comes from requirements.txt.
COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt

COPY configs/ configs/
COPY src/ src/
# Bakes in a trained checkpoint if one exists locally; otherwise mount it at runtime (see above).
COPY models/ models/

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "src.deployment.app:app", "--host", "0.0.0.0", "--port", "8000"]
