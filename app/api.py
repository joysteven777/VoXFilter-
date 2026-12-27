import io
from contextlib import asynccontextmanager
from typing import Any, Dict

import librosa
import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.inference import SPOOF_THRESHOLD, get_predictor
from src.features import DURATION_SEC, SAMPLE_RATE


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Preload the 1D-CNN weights once at server startup
    get_predictor()
    yield


app = FastAPI(title="VoxFilter API", version="2.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_audio(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes to a float32 waveform and sample rate."""
    try:
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return np.asarray(wav, dtype=np.float32), int(sr)
    except Exception:
        wav, sr = librosa.load(io.BytesIO(raw_bytes), sr=None, mono=True)
        return np.asarray(wav, dtype=np.float32), int(sr)


@app.get("/health")
def health() -> Dict[str, Any]:
    predictor = get_predictor()
    return {
        "status": "ok",
        "torch_available": predictor.torch_ready,
        "dummy_mode": predictor.using_dummy_weights,
        "status_reason": predictor.status_reason,
        "sample_rate": SAMPLE_RATE,
        "duration_sec": DURATION_SEC,
        "threshold": SPOOF_THRESHOLD,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        waveform, sr = _decode_audio(raw_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio file: {exc}") from exc

    if waveform.size == 0:
        raise HTTPException(status_code=400, detail="Decoded audio contains no samples.")

    try:
        predictor = get_predictor()
        return predictor.predict_waveform(waveform, sr=sr)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc