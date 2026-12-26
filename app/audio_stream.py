import io
from typing import Iterator, List, Optional, Tuple

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.features import NUM_SAMPLES, SAMPLE_RATE, standardize_audio


def list_input_devices() -> List[Tuple[int, str]]:
    devices = sd.query_devices()
    results: List[Tuple[int, str]] = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) > 0:
            results.append((idx, str(dev.get("name", f"Device {idx}"))))
    return results


def record_one_second(device: Optional[int] = None) -> np.ndarray:
    recording = sd.rec(
        frames=NUM_SAMPLES,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return standardize_audio(np.squeeze(recording), SAMPLE_RATE)


def chunk_wav_bytes(wav_bytes: bytes) -> Iterator[np.ndarray]:
    waveform, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    audio = np.asarray(waveform, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=-1)

    if int(sr) != SAMPLE_RATE and audio.size > 0:
        audio = librosa.resample(audio, orig_sr=int(sr), target_sr=SAMPLE_RATE).astype(np.float32)

    if audio.size == 0:
        yield np.zeros(NUM_SAMPLES, dtype=np.float32)
        return

    for start in range(0, audio.shape[0], NUM_SAMPLES):
        yield standardize_audio(audio[start : start + NUM_SAMPLES], SAMPLE_RATE)


def waveform_to_wav_bytes(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    chunk = standardize_audio(np.asarray(waveform, dtype=np.float32), int(sr))
    buf = io.BytesIO()
    sf.write(buf, chunk, samplerate=SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()