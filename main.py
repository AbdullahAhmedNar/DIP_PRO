"""
main.py
======
FastAPI backend for the Digital Image Processing web application.

Run it with:

    pip install -r requirements.txt
    uvicorn main:app --reload

Then open http://127.0.0.1:8000

The front-end (frontend/index.html) uploads an image + the chosen filter +
its slider values.  The backend applies the filter (all filters live in
``image_filters.py`` and are written from scratch with NumPy) and returns a PNG.
The browser repeats the request on the previous result, which gives the
bonus "apply more than one filter one after the other" for free.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

import image_filters as filters

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "frontend"

# Images are scaled down before processing to keep the demo responsive and
# to bound the memory used by the convolution / median / KNN operations.
MAX_SIDE = 1280
KNN_MAX_SIDE = 900
MAX_UPLOAD_BYTES = 4 * 1024 * 1024 if os.getenv("VERCEL") == "1" else 20 * 1024 * 1024

app = FastAPI(title="ImageLab Digital Image Processing Studio", version="1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _open_image(data: bytes, max_side: int) -> np.ndarray:
    """Decode the uploaded bytes and return an RGB numpy array."""
    if len(data) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Image is too large (max {limit_mb:g} MB).")
    try:
        pil = Image.open(io.BytesIO(data))
        pil.load()
    except (UnidentifiedImageError, OSError, ValueError,
            Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    # convert() handles RGB, grayscale, RGBA, palette and CMYK inputs
    pil = pil.convert("RGB")
    if max_side and max(pil.size) > max_side:
        scale = max_side / float(max(pil.size))
        new_size = (max(1, round(pil.width * scale)),
                    max(1, round(pil.height * scale)))
        pil = pil.resize(new_size, Image.Resampling.LANCZOS)
    return np.asarray(pil)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page front-end."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    """Small endpoint used to check that the server is running."""
    return {
        "status": "ok",
        "max_side": MAX_SIDE,
        "knn_max_side": KNN_MAX_SIDE,
        "max_upload_bytes": MAX_UPLOAD_BYTES,
    }


@app.post("/api/apply")
async def apply(
    image: UploadFile = File(...),
    filter: str = Form(...),                  # noqa: A002 - name used by the UI
    params: str = Form("{}"),
) -> Response:
    """Apply one filter to the uploaded image and return the result as PNG."""
    try:
        options = json.loads(params) if params else {}
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="params must be valid JSON.")
    if not isinstance(options, dict):
        raise HTTPException(status_code=400, detail="params must be a JSON object.")

    max_side = KNN_MAX_SIDE if filter == "segment_knn" else MAX_SIDE
    data = await image.read()
    img = _open_image(data, max_side)

    try:
        result = filters.apply_filter(img, filter, options)
    except ValueError as exc:                 # unknown filter name
        raise HTTPException(status_code=400, detail=str(exc))

    buffer = io.BytesIO()
    Image.fromarray(result).save(buffer, format="PNG")
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )
