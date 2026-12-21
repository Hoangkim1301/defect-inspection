"""Backward-compatible entry point: PatchCore through `run_model.py`."""
from run_model import main

if __name__ == "__main__":
    main(default_model="patchcore")
