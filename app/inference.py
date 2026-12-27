import time
from pathlib import Path
from typing import Any, Dict, Optional

import librosa
import numpy as np

from src.features import DURATION_SEC, NUM_SAMPLES, SAMPLE_RATE, extract_lfcc

DEFAULT_WEIGHTS_PATH = Path("models/voxfilter_1dcnn.pt")
SPOOF_THRESHOLD = 0.65       # Red Deepfake alert cutoff
UNCERTAIN_THRESHOLD = 0.50   # Borderline zone (0.50 - 0.64 -> Uncertain / Retry)
MIN_ACTIVE_RMS = 0.0025      # Catches single words like "hello" while blocking silence
MIN_SPEECH_PEAK = 0.010      # Minimum peak amplitude to reject room hum

try:
    import torch
    from src.model import VoxFilter1DCNN

    TORCH_AVAILABLE = True
    TORCH_IMPORT_ERROR: Optional[str] = None
except Exception as exc:
    torch = None
    VoxFilter1DCNN = None
    TORCH_AVAILABLE = False
    TORCH_IMPORT_ERROR = str(exc)


def _active_speech_rms(wav: np.ndarray, sr: int) -> float:
    """Compute 95th-percentile RMS over 50 ms frames so even one word ('hello') is detected."""
    if len(wav) == 0:
        return 0.0
    frame_len = max(1, int(sr * 0.05))
    if len(wav) < frame_len:
        return float(np.sqrt(np.mean(wav ** 2)))
    n_frames = len(wav) // frame_len
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return float(np.percentile(frame_rms, 95))


class VoxFilterPredictor:
    """Runs 8 kHz 3-second LFCC extraction and VoxFilter1DCNN inference."""

    def __init__(self, weights_path: Path = DEFAULT_WEIGHTS_PATH, device: str = "cpu") -> None:
        self.weights_path = Path(weights_path)
        self.device = device
        self.model = None
        self.torch_ready = TORCH_AVAILABLE
        self.using_dummy_weights = True
        self.status_reason = "torch_unavailable" if not TORCH_AVAILABLE else "weights_missing"

        if TORCH_AVAILABLE:
            self._init_torch_model()

    def _init_torch_model(self) -> None:
        assert torch is not None and VoxFilter1DCNN is not None
        torch_device = torch.device(self.device)
        model = VoxFilter1DCNN().to(torch_device)
        model.eval()

        if self.weights_path.exists():
            state_dict = torch.load(self.weights_path, map_location=torch_device)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)
            model.eval()
            self.model = model
            self.using_dummy_weights = False
            self.status_reason = "loaded_checkpoint"
        else:
            self.model = model
            self.using_dummy_weights = True
            self.status_reason = "weights_missing"

    def predict_waveform(self, waveform: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, Any]:
        start = time.perf_counter()

        wav = np.asarray(waveform, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if len(wav) > 0:
            wav = wav - float(np.mean(wav))

        # Pick loudest 3-second window if clip is longer
        win = int(sr * DURATION_SEC)
        if len(wav) > win:
            step = max(1, win // 6)
            starts = range(0, len(wav) - win + 1, step)
            best_s = max(starts, key=lambda s: float(np.mean(wav[s : s + win] ** 2)))
            wav = wav[best_s : best_s + win]

        active_rms = _active_speech_rms(wav, int(sr))
        peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0

        # Block silence / room hum without blocking short words like "hello"
        if active_rms < MIN_ACTIVE_RMS or peak < MIN_SPEECH_PEAK:
            print(f"[VoxFilter] SILENCE BLOCKED | active_rms={active_rms:.4f} | peak={peak:.4f}")
            return {
                "label": "No Speech Detected",
                "spoof_probability": 0.0,
                "confidence": 0.0,
                "latency_ms": round((time.perf_counter() - start) * 1000.0, 1),
                "sample_rate": SAMPLE_RATE,
                "torch_available": self.torch_ready,
                "dummy_mode": self.using_dummy_weights,
                "status_reason": self.status_reason,
                "samples_processed": NUM_SAMPLES,
            }

        # Trim silence around short words (down to 0.2s) before LFCC extraction
        trimmed, _ = librosa.effects.trim(wav, top_db=25, frame_length=256, hop_length=64)
        if len(trimmed) >= int(sr * 0.20):
            wav = trimmed

        features = np.asarray(extract_lfcc(wav, int(sr)), dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != 60 or features.shape[1] < 16:
            raise ValueError(f"Expected LFCC shape (60, >=16), got {features.shape}")

        if self.torch_ready and self.model is not None and not self.using_dummy_weights:
            assert torch is not None
            tensor = torch.from_numpy(features).unsqueeze(0).to(torch.device(self.device))
            with torch.inference_mode():
                logit = self.model(tensor)
                spoof_prob = float(torch.sigmoid(logit).squeeze().item())
        else:
            spoof_prob = 0.5

        if spoof_prob >= SPOOF_THRESHOLD:
            label = "Deepfake"
            confidence_prob = spoof_prob
        elif spoof_prob >= UNCERTAIN_THRESHOLD:
            label = "Uncertain (Retry)"
            confidence_prob = spoof_prob
        else:
            label = "Authentic"
            confidence_prob = 1.0 - spoof_prob

        print(
            f"[VoxFilter] {label} | spoof_prob={spoof_prob:.4f} | "
            f"active_rms={active_rms:.4f} | peak={peak:.4f}"
        )

        return {
            "label": label,
            "spoof_probability": round(spoof_prob, 4),
            "confidence": round(confidence_prob * 100.0, 1),
            "latency_ms": round((time.perf_counter() - start) * 1000.0, 1),
            "sample_rate": SAMPLE_RATE,
            "torch_available": self.torch_ready,
            "dummy_mode": self.using_dummy_weights,
            "status_reason": self.status_reason,
            "samples_processed": NUM_SAMPLES,
        }


_predictor: Optional[VoxFilterPredictor] = None


def get_predictor() -> VoxFilterPredictor:
    global _predictor
    if _predictor is None:
        _predictor = VoxFilterPredictor()
    return _predictor