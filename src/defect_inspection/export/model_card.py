"""Model card written next to model.onnx. Unknown values stay None until measured."""
import json
from pathlib import Path

SCHEMA_VERSION = "0.1"


def write_model_card(path: Path, card: dict) -> None:
    card = {"schema_version": SCHEMA_VERSION, **card}
    Path(path).write_text(json.dumps(card, indent=2))
