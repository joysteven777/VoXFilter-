import io
import os
from typing import Any, Dict

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.inference import get_predictor
from src.features import SAMPLE_RATE

app = FastAPI(title="VoxFilter API", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "sample_rate": SAMPLE_RATE,
        "torch_available": predictor.torch_ready,
        "dummy_mode": predictor.using_dummy_weights,
        "status_reason": predictor.status_reason,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing audio filename.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        waveform, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to decode WAV audio: {exc}") from exc

    predictor = get_predictor()
    try:
        result = predictor.predict_waveform(np.asarray(waveform, dtype=np.float32), sr=int(sr))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return JSONResponse(
        content={
            "label": result["label"],
            "spoof_probability": result["spoof_probability"],
            "confidence": result["confidence"],
            "latency_ms": result["latency_ms"],
            "sample_rate": result["sample_rate"],
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.api:app",
        host=os.getenv("VOXFILTER_HOST", "127.0.0.1"),
        port=int(os.getenv("VOXFILTER_PORT", "8000")),
        reload=False,
    )