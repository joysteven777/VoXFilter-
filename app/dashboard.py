import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st

from app.audio_stream import (
    LOOPBACK_AVAILABLE,
    decode_wav_bytes,
    list_input_devices,
    record_audio,
    record_system_audio,
    slice_overlapping_chunks,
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

    st.divider()
    listen_laptop_audio = st.checkbox(
        "Listen to Laptop Audio (Live Call Mode)",
        value=False,
        help="Captures digital audio playing inside your laptop without room echo.",
    )

    if listen_laptop_audio:
        if LOOPBACK_AVAILABLE:
            st.info("Live Call Mode ON: capturing 4.5s of laptop speaker audio.")
        else:
            st.error("Run 'pip install PyAudioWPatch' and restart Streamlit.")
        selected_device = None
    else:
        devices = list_input_devices()
        device_labels = ["Default Mic"] + [f"{idx}: {name}" for idx, name in devices]
        selected = st.selectbox("Input Device", device_labels)
        selected_device = None if selected == "Default Mic" else int(selected.split(":", 1)[0])

    alert_threshold = st.slider("Scam Alert Threshold", 0.50, 0.95, 0.55, 0.05)


def analyze_audio(full_audio: np.ndarray, source_name: str, multi_window: bool = False) -> None:
    chunks = slice_overlapping_chunks(full_audio) if multi_window else [full_audio]

    speech_probs = []
    latencies = []
    sample_rate_out = SAMPLE_RATE

    for idx, chunk in enumerate(chunks, start=1):
        wav_bytes = waveform_to_wav_bytes(chunk, sr=SAMPLE_RATE)
        resp = requests.post(
            f"{API_URL}/predict",
            files={"file": (f"{source_name}_{idx}.wav", wav_bytes, "audio/wav")},
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        latencies.append(float(data["latency_ms"]))
        sample_rate_out = data["sample_rate"]
        if data["label"] != "No Speech Detected":
            speech_probs.append(float(data["spoof_probability"]))

    # Let you play back what VoxFilter actually heard
    st.audio(waveform_to_wav_bytes(full_audio, sr=SAMPLE_RATE), format="audio/wav")

    is_silent = len(speech_probs) == 0
    spoof_prob = 0.0 if is_silent else round(float(np.mean(speech_probs)), 4)
    avg_latency = round(float(np.mean(latencies)), 1) if latencies else 0.0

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
    c4.metric("CPU Latency", f"{avg_latency} ms")

    if len(speech_probs) > 1:
        st.caption(f"Combined {len(speech_probs)} overlapping 3s windows: {[round(p, 2) for p in speech_probs]}")

    if is_silent:
        st.warning(f"No speech detected in {source_name} — make sure audio is playing or speak clearly.")
    elif is_alert:
        st.error(
            f"SCAM / DEEPFAKE ALERT: {source_name} crossed threshold "
            f"({spoof_prob:.2f} >= {alert_threshold:.2f})"
        )
    elif is_uncertain:
        st.warning(
            f"Uncertain / Background Noise ({spoof_prob:.2f}) — please retry with clear speech."
        )
    else:
        st.info(f"Authentic / Low Risk: {source_name}")

    duration_display = max(0.1, len(full_audio) / float(SAMPLE_RATE))
    fig, ax = plt.subplots(figsize=(8, 2.5))
    spec = librosa.amplitude_to_db(
        np.abs(librosa.stft(full_audio, n_fft=256, hop_length=80, win_length=200)),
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
            "latency_ms": avg_latency,
            "sample_rate": sample_rate_out,
        },
    )


tab1, tab2 = st.tabs(["Live Capture (Mic / Laptop Audio)", "WAV Upload"])

with tab1:
    if listen_laptop_audio:
        st.caption("Start playing the voice clip on your laptop first, then click the button below.")
        if st.button("Record 4.5s Laptop Audio & Analyze"):
            try:
                with st.spinner("Listening to laptop audio (4.5 seconds)..."):
                    audio, dev_name = record_system_audio(
                        duration_sec=4.5,
                        target_sr=SAMPLE_RATE,
                    )
                st.caption(f"Captured from: {dev_name}")
                analyze_audio(audio, "laptop_audio", multi_window=True)
            except Exception as exc:
                st.error(f"Could not capture laptop audio: {exc}")
    else:
        if st.button("Record 3s Mic & Analyze"):
            with st.spinner("Recording 3 seconds from mic at 8 kHz..."):
                audio = record_audio(duration_sec=DURATION_SEC, sr=SAMPLE_RATE, device=selected_device)
            analyze_audio(audio, "mic_3s", multi_window=False)

with tab2:
    uploaded = st.file_uploader("Upload .wav file", type=["wav"])
    if uploaded is not None and st.button("Analyze Uploaded WAV"):
        full_wav = decode_wav_bytes(uploaded.getvalue())
        analyze_audio(full_wav, uploaded.name, multi_window=True)

st.subheader("Detection Logs")
if st.session_state.logs:
    st.dataframe(pd.DataFrame(st.session_state.logs), width="stretch")