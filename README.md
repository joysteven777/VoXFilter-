# VoxFilter: Real-Time Lightweight Deepfake Voice Detection in Telephony Audio

**Team:** Joy Steven (`1BI24AI025`) & Shreenivas C.K (`1BI24AI051`)  
**Institution:** Bangalore Institute of Technology (BIT) — Dept. of AI & ML  
**Goal:** Detect AI-cloned (deepfake) voices on compressed **8 kHz telephony audio** in **1-second chunks**, running locally on a **standard laptop CPU in under 50 ms** using **LFCC features** and a **lightweight 1D-CNN (< 500k parameters)**.

---

## 1. Parallel Team Split (Zero Merge Conflicts)

We are building this project in parallel by splitting at the **model boundary**. Each teammate works on their own branch and folder while strictly following the **Shared Contract** in Section 2.

| Area | Track A — AI & Training (Kaggle GPU) | Track B — Live Audio, API & UI (Laptop CPU) |
| :--- | :--- | :--- |
| **Git Branch** | `ml-training` | `live-app` |
| **Folders Owned** | `training/`, `models/` | `app/` |
| **Core Tasks** | 1. Load **ASVspoof 2019 LA** on Kaggle T4 GPU<br>2. Simulate 8 kHz + G.711 μ-law phone compression & noise<br>3. Train lightweight 1D-CNN (< 500k params)<br>4. Evaluate EER, Accuracy, ROC & Confusion Matrix on 8 kHz Eval split + **ASVspoof 2021 LA**<br>5. Export `models/voxfilter_1dcnn.pt` | 1. Set up local `.venv` & `requirements.txt`<br>2. Build 1-second audio capture (Live Mic, VoIP Loopback, and WAV Upload fallback)<br>3. Build **FastAPI + Uvicorn** `/predict` backend<br>4. Build **Streamlit** dashboard (live 8 kHz spectrogram, verdict, confidence %, CPU ms latency, scam alert, logs)<br>5. Start with a dummy predictor, then plug in `voxfilter_1dcnn.pt` |

---

## 2. Non-Negotiable Shared Contract

> **CRITICAL FOR BOTH AI ASSISTANTS:** Never change these shapes, sampling rates, or API keys without updating both teammates. Both `training/` and `app/` must import the exact same `src/features.py` and `src/model.py`.

### A. Audio Standard
* **Sample Rate:** `8000 Hz` (4 kHz Nyquist cutoff, matching PSTN/VoIP telephony)
* **Channels:** Mono (`1` channel)
* **Data Type:** `float32`, normalized to `[-1.0, 1.0]`
* **Chunk Length:** Exactly `1.0 second` (`8000` samples).
  * If shorter than `8000` samples: zero-pad at the end.
  * If longer than `8000` samples: slice into `8000`-sample windows (or center-crop during validation).
* **Audio Libraries:** Use `soundfile` + `librosa` + `scipy` (avoid `torchaudio` audio-loading backends to prevent Windows `torchcodec` errors).

### B. LFCC Feature Extraction (`src/features.py`)
* **Function Signature:** `extract_lfcc(waveform: np.ndarray, sr: int = 8000) -> np.ndarray`
* **Fixed Parameters:**
  * `n_fft = 256`
  * `win_length = 200` (25 ms at 8 kHz)
  * `hop_length = 80` (10 ms at 8 kHz)
  * `n_filters = 40` (linearly spaced triangular filterbank from `0 Hz` to `4000 Hz`)
  * `n_lfcc = 40` (DCT-II applied to log filterbank energies)
  * **Fixed Time Frames:** Pad or trim along the time axis to exactly `100` frames.
* **Exact Output Shape:** `(40, 100)` as `float32` (with per-clip mean/variance normalization).

### C. Lightweight 1D-CNN Model (`src/model.py`)
* **Class Name:** `VoxFilter1DCNN(nn.Module)`
* **Input Tensor Shape:** `(batch_size, 40, 100)` — treating the `40` LFCC coefficients as 1D input channels across `100` time steps.
* **Output Tensor Shape:** `(batch_size, 1)` raw logit.
  * Apply `torch.sigmoid(logit)` to get `spoof_probability` in `[0.0, 1.0]`.
  * **Label Convention:** `0 = Authentic (Bonafide)`, `1 = Deepfake (Spoof)`.
* **Size & Speed Target:** `< 500,000` trainable parameters, `< 2 MB` checkpoint file, `< 50 ms` CPU inference per 1-second chunk.
* **Saved Checkpoint Path:** `models/voxfilter_1dcnn.pt` (saved via `torch.save(model.state_dict(), "models/voxfilter_1dcnn.pt")`).

### D. FastAPI Inference Endpoint (`app/api.py`)
* **URL:** `http://127.0.0.1:8000/predict`
* **Method:** `POST` (accepts uploaded `.wav` file bytes via `multipart/form-data` with field name `file`)
* **JSON Response Schema:**
  ```json
  {
    "label": "Deepfake",
    "spoof_probability": 0.942,
    "confidence": 94.2,
    "latency_ms": 14.3,
    "sample_rate": 8000
  }
  ```

---

## 3. Repository Folder Structure

```text
voxfilter/
├── README.md               # This shared specification
├── requirements.txt        # Shared Python dependencies
├── src/                    # SHARED CONTRACT (keep identical on both branches)
│   ├── features.py         # 8 kHz resampling + 40x100 LFCC extractor
│   └── model.py            # VoxFilter1DCNN (< 500k parameters)
├── training/               # TRACK A ONLY (Kaggle GPU)
│   ├── dataset.py          # ASVspoof loader + 8 kHz G.711 μ-law augmentation
│   ├── train.py            # Training loop + early stopping
│   └── evaluate.py         # EER, Accuracy, ROC curve, Confusion Matrix
├── app/                    # TRACK B ONLY (Local Laptop)
│   ├── audio_stream.py     # 1-second sounddevice mic & VoIP loopback capture
│   ├── api.py              # FastAPI + Uvicorn /predict server
│   └── dashboard.py        # Streamlit live UI + spectrogram + logs + alerts
└── models/
    └── voxfilter_1dcnn.pt  # Trained PyTorch weights (uploaded by Track A)
```

---

## 4. Tech Stack (`requirements.txt`)

```text
torch
librosa
soundfile
sounddevice
scipy
numpy
pandas
scikit-learn
matplotlib
fastapi
uvicorn
python-multipart
requests
streamlit
```

---

## 5. Git Sync Rules
1. Lock `src/features.py` and `src/model.py` on `main` first.
2. Track A pushes only to `ml-training`; Track B pushes only to `live-app`.
3. Never edit each other's folders (`training/` vs. `app/`).
4. Once `models/voxfilter_1dcnn.pt` is trained, Track A pushes it to `main`, Track B pulls `main`, and swaps the dummy predictor for the real weights.

---

## 6. Prompt for Teammate's Gemini Chat

Copy and paste this message right after uploading `README.md` into a new Gemini chat:

> "I am building **VoxFilter** with my teammate. I have uploaded our `README.md` project specification. I am handling **Track [A / B]**. Please strictly follow the exact audio format (8 kHz, 1 second), LFCC shape `(40, 100)`, `VoxFilter1DCNN` contract, label mapping (`0 = Authentic`, `1 = Deepfake`), and FastAPI JSON schema defined in `README.md` so my code integrates seamlessly with my teammate's code. Let's start with my first step."