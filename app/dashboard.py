from typing import Any, Dict, List

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from app.audio_stream import (
    chunk_wav_bytes,
    list_input_devices,
    record_one_second,
    waveform_to_wav_bytes,
)
from src.features import SAMPLE_RATE

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="VoxFilter Live Console", layout="wide")
st.title("VoxFilter — Track B Live Console")

if "logs" not in st.session_state:
    st.session_state.logs: List[Dict[str, Any]] = []

with st.sidebar:
    st.header("Backend Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success("API Online")
        st.caption(f"Mode: {'Dummy / Fallback' if health.get('dummy_mode') else 'Real 1D-CNN'}")
        st.caption(f"Torch available: {health.get('torch_available')}")
    except Exception:
        st.error("API Offline (start uvicorn on port 8000)")

    devices = list_input_devices()
    device_labels = ["Default Mic"] + [f"{idx}: {name}" for idx, name in devices]
    selected = st.selectbox("Input Device", device_labels)
    selected_device = None if selected == "Default Mic" else int(selected.split(":", 1)[0])
    alert_threshold = st.slider("Scam Alert Threshold", 0.1, 0.95, 0.5, 0.05)


def send_chunk(chunk: np.ndarray, source_name: str) -> None:
    wav_bytes = waveform_to_wav_bytes(chunk, sr=SAMPLE_RATE)
    resp = requests.post(
        f"{API_URL}/predict",
        files={"file": (f"{source_name}.wav", wav_bytes, "audio/wav")},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()

    spoof_prob = float(data["spoof_probability"])
    is_alert = spoof_prob >= alert_threshold

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verdict", data["label"])
    c2.metric("Confidence", f"{data['confidence']}%")
    c3.metric("Spoof Prob", f"{spoof_prob:.3f}")
    c4.metric("CPU Latency", f"{data['latency_ms']} ms")

    if is_alert:
        st.error(
            f"SCAM / DEEPFAKE ALERT: {source_name} crossed threshold "
            f"({spoof_prob:.2f} >= {alert_threshold:.2f})"
        )
    else:
        st.info(f"Authentic / Low Risk: {source_name}")

    fig, ax = plt.subplots(figsize=(8, 2.5))
    spec = librosa.amplitude_to_db(
        np.abs(librosa.stft(chunk, n_fft=256, hop_length=80, win_length=200)),
        ref=np.max,
    )
    img = ax.imshow(spec, origin="lower", aspect="auto", extent=[0, 1, 0, SAMPLE_RATE / 2])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hz")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    st.pyplot(fig)
    plt.close(fig)

    st.session_state.logs.insert(
        0,
        {
            "source": source_name,
            "label": data["label"],
            "spoof_probability": spoof_prob,
            "confidence": data["confidence"],
            "latency_ms": data["latency_ms"],
            "sample_rate": data["sample_rate"],
        },
    )


tab1, tab2 = st.tabs(["1-Second Mic Capture", "WAV Upload"])

with tab1:
    if st.button("Record 1s & Analyze"):
        with st.spinner("Recording 1 second at 8 kHz..."):
            chunk = record_one_second(device=selected_device)
        send_chunk(chunk, "mic_1s")

with tab2:
    uploaded = st.file_uploader("Upload .wav file", type=["wav"])
    if uploaded is not None and st.button("Analyze Uploaded WAV"):
        for i, chunk in enumerate(chunk_wav_bytes(uploaded.getvalue()), start=1):
            send_chunk(chunk, f"{uploaded.name}_chunk_{i}")

st.subheader("Detection Logs")
if st.session_state.logs:
    st.dataframe(pd.DataFrame(st.session_state.logs), width="stretch")