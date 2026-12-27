import numpy as np
import librosa
from scipy.fftpack import dct

SAMPLE_RATE = 8000
DURATION_SEC = 3.0
NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SEC)  # 24,000 samples
N_FFT = 512
WIN_LENGTH = 200   # 25 ms at 8 kHz
HOP_LENGTH = 80    # 10 ms at 8 kHz -> 301 frames per 3s clip
N_FILTERS = 40
N_LFCC = 20        # 20 static + 20 delta + 20 delta-delta = 60 channels
FEATURE_DIM = N_LFCC * 3


def _linear_filterbank(sr: int, n_fft: int, n_filters: int) -> np.ndarray:
    """Create linearly spaced triangular filters from 0 to sr/2 (4 kHz)."""
    n_bins = n_fft // 2 + 1
    freqs = np.linspace(0, sr / 2, n_bins)
    edges = np.linspace(0, sr / 2, n_filters + 2)
    fb = np.zeros((n_filters, n_bins), dtype=np.float32)

    for i in range(n_filters):
        left, center, right = edges[i], edges[i + 1], edges[i + 2]
        rising = (freqs >= left) & (freqs <= center)
        falling = (freqs >= center) & (freqs <= right)
        fb[i, rising] = (freqs[rising] - left) / (center - left + 1e-8)
        fb[i, falling] = (right - freqs[falling]) / (right - center + 1e-8)
    return fb


_LINEAR_FB = _linear_filterbank(SAMPLE_RATE, N_FFT, N_FILTERS)


def standardize_audio(waveform: np.ndarray, orig_sr: int) -> np.ndarray:
    """Convert to mono float32, resample to 8 kHz, and fix length to 3.0s."""
    wav = np.asarray(waveform, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1)
    if len(wav) > 0:
        wav = wav - float(np.mean(wav))
    if orig_sr != SAMPLE_RATE:
        wav = librosa.resample(wav, orig_sr=orig_sr, target_sr=SAMPLE_RATE)

    if len(wav) > NUM_SAMPLES:
        step = max(1, NUM_SAMPLES // 6)
        starts = range(0, len(wav) - NUM_SAMPLES + 1, step)
        best_s = max(starts, key=lambda s: float(np.mean(wav[s : s + NUM_SAMPLES] ** 2)))
        wav = wav[best_s : best_s + NUM_SAMPLES]
    elif len(wav) < NUM_SAMPLES:
        if len(wav) == 0:
            wav = np.zeros(NUM_SAMPLES, dtype=np.float32)
        else:
            wav = np.pad(wav, (0, NUM_SAMPLES - len(wav)), mode="wrap")

    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = wav / peak
    return wav.astype(np.float32)


def extract_lfcc(waveform: np.ndarray, orig_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return 60-dim LFCC feature matrix of shape (60, 301) as float32."""
    wav = standardize_audio(waveform, orig_sr)
    stft = librosa.stft(wav, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH)
    power_spec = np.abs(stft) ** 2

    linear_energy = np.dot(_LINEAR_FB, power_spec)
    log_energy = np.log(linear_energy + 1e-8)
    lfcc = dct(log_energy, type=2, axis=0, norm="ortho")[:N_LFCC]

    delta = librosa.feature.delta(lfcc, order=1)
    delta2 = librosa.feature.delta(lfcc, order=2)
    feats = np.vstack([lfcc, delta, delta2]).astype(np.float32)

    mean = feats.mean(axis=1, keepdims=True)
    std = feats.std(axis=1, keepdims=True) + 1e-6
    return (feats - mean) / std
