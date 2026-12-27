import io
from typing import List, Optional, Tuple

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.features import DURATION_SEC, NUM_SAMPLES, SAMPLE_RATE


def list_input_devices() -> List[Tuple[int, str]]:
    """Return available audio input devices as (index, name)."""
    devices = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev.get("max_input_channels", 0) > 0:
            devices.append((idx, str(dev.get("name", f"Device {idx}"))))
    return devices


def record_audio(
    duration_sec: float = DURATION_SEC,
    sr: int = SAMPLE_RATE,
    device: Optional[int] = None,
) -> np.ndarray:
    """Record mono float32 audio from the microphone."""
    n_samples = int(sr * duration_sec)
    recording = sd.rec(
        n_samples,
        samplerate=sr,
        channels=1,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return np.asarray(recording[:, 0], dtype=np.float32)


def record_one_second(device: Optional[int] = None) -> np.ndarray:
    """Backward-compatible helper that records one model window (3s at 8 kHz)."""
    return record_audio(duration_sec=DURATION_SEC, sr=SAMPLE_RATE, device=device)


def waveform_to_wav_bytes(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode a mono float32 waveform into WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(waveform, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def chunk_wav_bytes(raw_bytes: bytes) -> List[np.ndarray]:
    """Decode WAV bytes, resample to 8 kHz mono, and split into 3-second chunks."""
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if int(sr) != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=int(sr), target_sr=SAMPLE_RATE)

    if len(wav) <= NUM_SAMPLES:
        return [wav]

    chunks = []
    for start in range(0, len(wav), NUM_SAMPLES):
        seg = wav[start : start + NUM_SAMPLES]
        if len(seg) >= SAMPLE_RATE // 2:
            chunks.append(seg)
    return chunks if chunks else [wav]