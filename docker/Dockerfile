# Slim inference image: ONNX Runtime + FastAPI, no torch. Mount the model directory at /models
# (model.onnx + model_card.md [+ bank.npy for PatchCore]); do not bake licensed data or weights into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MODEL_DIR=/models
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]"

RUN useradd --create-home --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"
CMD ["uvicorn", "--factory", "defect_inspection.serve.app:app_factory", "--host", "0.0.0.0", "--port", "8000"]
