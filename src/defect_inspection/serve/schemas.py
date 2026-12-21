from pydantic import BaseModel


class Health(BaseModel):
    status: str
    model_name: str
    kind: str


class Prediction(BaseModel):
    label: str | None
    score: float
    threshold: float | None
    latency_ms: float
    heatmap_png_base64: str | None = None
