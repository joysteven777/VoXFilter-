import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from app.audio_stream import (
    chunk_wav_bytes,
    list_input_devices,
    record_audio,
    waveform_to_wav_bytes,
)
from src.features import DURATION_SEC, SAMPLE_RATE

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="VoxFilter Live Console", layout="wide")
st.title("VoxFilter — Live Console")

if "logs" not in st.session_state:
    st.session_state.logs = []

with st.sidebar:
    st.header("Backend Status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success("API Online")
        st.caption(f"Mode: {'Dummy / Fallback' if health.get('dummy_mode') else 'Real 1D-CNN'}")
        st.caption(f"Torch available: {health.get('torch_available')}")
        st.caption(f"Audio: {int(SAMPLE_RATE / 1000)} kHz / {DURATION_SEC:.0f}s window")
    except Exception:
        st.error("API Offline (start uvicorn on port 8000)")

    devices = list_input_devices()
    device_labels = ["Default Mic"] + [f"{idx}: {name}" for idx, name in devices]
    selected = st.selectbox("Input Device", device_labels)
    selected_device = None if selected == "Default Mic" else int(selected.split(":", 1)[0])
    alert_threshold = st.slider("Scam Alert Threshold", 0.50, 0.95, 0.65, 0.05)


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
    is_silent = data["label"] == "No Speech Detected"
    is_alert = (not is_silent) and (spoof_prob >= alert_threshold)
    is_uncertain = (not is_silent) and (not is_alert) and (spoof_prob >= 0.50)

    if is_silent:
        verdict = "No Speech Detected"
        display_conf = 0.0
    elif is_alert:
        verdict = "Deepfake"
        display_conf = round(spoof_prob * 100.0, 1)
    elif is_uncertain:
        verdict = "Uncertain (Retry)"
        display_conf = round(spoof_prob * 100.0, 1)
    else:
        verdict = "Authentic"
        display_conf = round((1.0 - spoof_prob) * 100.0, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Verdict", verdict)
    c2.metric("Confidence", f"{display_conf}%")
    c3.metric("Spoof Prob", f"{spoof_prob:.3f}")
    c4.metric("CPU Latency", f"{data['latency_ms']} ms")

    if is_silent:
        st.warning(f"No speech detected in {source_name} — please speak clearly into the mic.")
    elif is_alert:
        st.error(
            f"SCAM / DEEPFAKE ALERT: {source_name} crossed threshold "
            f"({spoof_prob:.2f} >= {alert_threshold:.2f})"
        )
    elif is_uncertain:
        st.warning(
            f"Uncertain / Background Noise ({spoof_prob:.2f}) — please speak clearly for 3 seconds and retry."
        )
    else:
        st.info(f"Authentic / Low Risk: {source_name}")

    duration_display = max(0.1, len(chunk) / float(SAMPLE_RATE))
    fig, ax = plt.subplots(figsize=(8, 2.5))
    spec = librosa.amplitude_to_db(
        np.abs(librosa.stft(chunk, n_fft=256, hop_length=80, win_length=200)),
        ref=np.max,
    )
    img = ax.imshow(
        spec,
        origin="lower",
        aspect="auto",
        extent=[0, duration_display, 0, SAMPLE_RATE / 2],
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Hz")
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    st.pyplot(fig)
    plt.close(fig)

    st.session_state.logs.insert(
        0,
        {
            "source": source_name,
            "label": verdict,
            "spoof_probability": spoof_prob,
            "confidence": display_conf,
            "latency_ms": data["latency_ms"],
            "sample_rate": data["sample_rate"],
        },
    )


tab1, tab2 = st.tabs(["3-Second Mic Capture", "WAV Upload"])

with tab1:
    if st.button("Record 3s & Analyze"):
        with st.spinner("Recording 3 seconds at 8 kHz..."):
            chunk = record_audio(duration_sec=DURATION_SEC, sr=SAMPLE_RATE, device=selected_device)
        send_chunk(chunk, "mic_3s")

with tab2:
    uploaded = st.file_uploader("Upload .wav file", type=["wav"])
    if uploaded is not None and st.button("Analyze Uploaded WAV"):
        for i, chunk in enumerate(chunk_wav_bytes(uploaded.getvalue()), start=1):
            send_chunk(chunk, f"{uploaded.name}_chunk_{i}")

st.subheader("Detection Logs")
if st.session_state.logs:
    st.dataframe(pd.DataFrame(st.session_state.logs), width="stretch")