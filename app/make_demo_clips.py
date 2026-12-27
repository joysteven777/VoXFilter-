import os, time, edge_tts, librosa, soundfile as sf
from app.inference import VoxFilterPredictor

os.makedirs("demo_realistic", exist_ok=True)
predictor = VoxFilterPredictor()

CLIPS = [
    (
        "human_like_friend_male",
        "en-US-AndrewMultilingualNeural",
        "Hey, uh, sorry to bother you right now. My phone battery is about to die and my UPI stopped working... can you please send me two thousand rupees? I'll pay you right back tonight.",
    ),
    (
        "human_like_casual_male",
        "en-US-BrianMultilingualNeural",
        "Wait, hold on, can you hear me okay? The signal is really bad here. Listen, I'm stuck outside the office and I forgot my wallet, could you just transfer a little cash quickly?",
    ),
    (
        "human_like_friend_female",
        "en-US-AvaMultilingualNeural",
        "Oh, hi! Thank goodness you picked up. Look, I know this sounds crazy, um, my card just got declined at the hospital desk and I really need your help for five minutes.",
    ),
    (
        "human_like_coworker_female",
        "en-US-EmmaMultilingualNeural",
        "Hey, quick question—did you get my message earlier? The client wants us to confirm the account details before five o'clock, so just read me the code that popped up on your phone.",
    ),
]

for name, voice, text in CLIPS:
    wav_file = f"demo_realistic/{name}.wav"
    if not os.path.exists(wav_file):
        mp3 = f"demo_realistic/{name}.mp3"
        saved = False
        for attempt in range(3):
            try:
                edge_tts.Communicate(text, voice).save_sync(mp3)
                saved = True
                break
            except Exception:
                print(f"{name}: server busy, retrying ({attempt + 1}/3)...")
                time.sleep(3)
        if not saved:
            print(f"{name} -> skipped (server busy)")
            continue
        wav, _ = librosa.load(mp3, sr=8000, mono=True)
        sf.write(wav_file, wav, 8000, subtype="PCM_16")
        if os.path.exists(mp3):
            os.remove(mp3)
        time.sleep(2)

    wav, _ = librosa.load(wav_file, sr=8000, mono=True)
    res = predictor.predict_waveform(wav, sr=8000)
    print(f"{name:28s} -> {res['label']:18s} | score: {res['spoof_probability']}")