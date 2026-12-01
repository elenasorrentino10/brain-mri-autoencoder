"""HTTP inference server that follows the SageMaker container contract.

GET  /ping         -> 200 when the model is loaded
POST /invocations  -> body: a NumPy ``.npy`` array, one volume (x, y, z) or a
                      batch (n, x, y, z), already z-scored like the training data.
                      Answer: ``.npy`` images (n, h, w, 3) by default, or a PNG of
                      the first image when the request has ``Accept: image/png``.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
from flask import Flask, Response, request

from .data import pad_to_multiple


def create_app(model_path: str | Path | None = None) -> Flask:
    import keras

    model_path = Path(model_path or Path(os.environ.get("SM_MODEL_DIR", "/opt/ml/model")) / "model.keras")
    model = keras.models.load_model(model_path)
    app = Flask(__name__)

    @app.get("/ping")
    def ping():
        return Response("ok", status=200, mimetype="text/plain")

    @app.post("/invocations")
    def invocations():
        try:
            batch = np.load(io.BytesIO(request.get_data()), allow_pickle=False)
        except Exception:  # noqa: BLE001 - any parse error is a client error
            return Response("body must be a .npy array", status=400)
        if batch.ndim == 3:
            batch = batch[None]
        if batch.ndim != 4:
            return Response("expected shape (x, y, z) or (n, x, y, z)", status=400)
        batch = pad_to_multiple(batch.astype(np.float32))
        if batch.shape[1:] != tuple(model.input_shape[1:]):
            return Response(f"volume shape {batch.shape[1:]} does not match model "
                            f"input {tuple(model.input_shape[1:])}", status=400)
        images = model.predict(batch, verbose=0)

        buf = io.BytesIO()
        if "image/png" in request.headers.get("Accept", ""):
            from PIL import Image

            Image.fromarray((images[0] * 255).round().astype(np.uint8)).save(buf, format="PNG")
            return Response(buf.getvalue(), mimetype="image/png")
        np.save(buf, images.astype(np.float32))
        return Response(buf.getvalue(), mimetype="application/x-npy")

    return app
