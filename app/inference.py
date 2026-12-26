import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.features import NUM_SAMPLES, SAMPLE_RATE, extract_lfcc, standardize_audio

DEFAULT_WEIGHTS_PATH = Path("models/voxfilter_1dcnn.pt")
SPOOF_THRESHOLD = 0.5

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


class VoxFilterPredictor:
    """Runs LFCC extraction and VoxFilter1DCNN inference with a safe dummy fallback."""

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

        audio = standardize_audio(np.asarray(waveform, dtype=np.float32), int(sr))
        features = extract_lfcc(audio)
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[0] != 60 or features.shape[1] < 16:
            raise ValueError(f"Expected LFCC shape (60, >=16), got {features.shape}")

        if self.torch_ready and self.model is not None and not self.using_dummy_weights:
            assert torch is not None
            tensor = torch.from_numpy(features).unsqueeze(0).to(torch.device(self.device))
            with torch.inference_mode():
                logit = self.model(tensor)
                spoof_prob = float(torch.sigmoid(logit).squeeze().item())
        else:
            energy = float(np.mean(np.abs(audio)))
            spectral_spread = float(np.std(features))
            spoof_prob = float(
                np.clip(0.12 + energy * 1.1 + (spectral_spread - 1.0) * 0.05, 0.05, 0.95)
            )

        is_deepfake = spoof_prob >= SPOOF_THRESHOLD
        label = "Deepfake" if is_deepfake else "Authentic"
        confidence_prob = spoof_prob if is_deepfake else (1.0 - spoof_prob)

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