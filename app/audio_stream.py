import io
import time
from typing import List, Optional, Tuple

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.features import DURATION_SEC, NUM_SAMPLES, SAMPLE_RATE

try:
    import pyaudiowpatch as pyaudio

    LOOPBACK_AVAILABLE = True
except Exception:
    pyaudio = None
    LOOPBACK_AVAILABLE = False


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


def record_system_audio(
    duration_sec: float = 4.5,
    target_sr: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, str]:
    """Capture digital Windows speaker audio directly via WASAPI loopback."""
    if not LOOPBACK_AVAILABLE or pyaudio is None:
        raise RuntimeError(
            "PyAudioWPatch is not installed. Run 'pip install PyAudioWPatch' and restart Streamlit."
        )

    frames: List[bytes] = []

    with pyaudio.PyAudio() as p:
        try:
            loopback = p.get_default_wasapi_loopback()
        except Exception:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            loopback = None
            if default_speakers.get("isLoopbackDevice"):
                loopback = default_speakers
            else:
                for dev in p.get_loopback_device_info_generator():
                    if default_speakers["name"] in dev["name"]:
                        loopback = dev
                        break
            if loopback is None:
                raise RuntimeError("No Windows speaker loopback device found.")

        channels = max(1, int(loopback["maxInputChannels"]))
        native_sr = int(loopback["defaultSampleRate"])
        device_name = str(loopback["name"])

        def _callback(in_data, frame_count, time_info, status):
            frames.append(in_data)
            return (in_data, pyaudio.paContinue)

        with p.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=native_sr,
            frames_per_buffer=512,
            input=True,
            input_device_index=int(loopback["index"]),
            stream_callback=_callback,
        ):
            time.sleep(duration_sec)

    raw = b"".join(frames)
    if not raw:
        return np.zeros(int(target_sr * duration_sec), dtype=np.float32), device_name

    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(audio) // channels) * channels
        audio = audio[:usable].reshape(-1, channels).mean(axis=1)

    if native_sr != target_sr and len(audio) > 0:
        audio = librosa.resample(audio, orig_sr=native_sr, target_sr=target_sr)

    return np.asarray(audio, dtype=np.float32), device_name


def slice_overlapping_chunks(wav: np.ndarray, max_chunks: int = 5) -> List[np.ndarray]:
    """Split audio into full 3-second overlapping windows (no short leftover tails)."""
    wav = np.asarray(wav, dtype=np.float32)
    if len(wav) <= NUM_SAMPLES:
        return [wav]

    max_start = len(wav) - NUM_SAMPLES
    n_windows = min(max_chunks, max(2, int(np.ceil(len(wav) / (NUM_SAMPLES * 0.5)))))
    starts = np.linspace(0, max_start, num=n_windows, dtype=int)
    unique_starts = list(dict.fromkeys(int(s) for s in starts))
    return [wav[s : s + NUM_SAMPLES] for s in unique_starts]


def record_one_second(device: Optional[int] = None) -> np.ndarray:
    """Backward-compatible helper that records one model window (3s at 8 kHz)."""
    return record_audio(duration_sec=DURATION_SEC, sr=SAMPLE_RATE, device=device)


def waveform_to_wav_bytes(waveform: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    """Encode a mono float32 waveform into WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, np.asarray(waveform, dtype=np.float32), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def decode_wav_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV bytes and resample to 8 kHz mono float32."""
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if int(sr) != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=int(sr), target_sr=SAMPLE_RATE)
    return wav


def chunk_wav_bytes(raw_bytes: bytes) -> List[np.ndarray]:
    """Decode WAV bytes and split into full 3-second overlapping chunks."""
    return slice_overlapping_chunks(decode_wav_bytes(raw_bytes))