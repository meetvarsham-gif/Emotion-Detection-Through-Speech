import tkinter as tk
import sounddevice as sd
import soundfile as sf
import numpy as np
import joblib
from utils import extract_features

# -----------------------------
# CONFIG
# -----------------------------
DURATION = 3
SAMPLE_RATE = 22050

# -----------------------------
# LOAD MODEL
# -----------------------------
model = joblib.load("emotion_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# -----------------------------
# RECORD & PREDICT FUNCTION
# -----------------------------
def record_and_predict():
    status_label.config(text="Listening...", fg="orange")
    root.update()

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1
    )
    sd.wait()

    sf.write("live.wav", audio, SAMPLE_RATE)

    features = extract_features("live.wav")
    features = scaler.transform([features])

    prediction = model.predict(features)
    emotion = label_encoder.inverse_transform(prediction)[0]

    status_label.config(
        text=f"Detected Emotion: {emotion.upper()}",
        fg="green"
    )

# -----------------------------
# UI SETUP
# -----------------------------
root = tk.Tk()
root.title("Speech Emotion Detection")
root.geometry("500x300")
root.configure(bg="#1e1e1e")

# Title
title_label = tk.Label(
    root,
    text="Speech Emotion Detection",
    font=("Segoe UI", 18, "bold"),
    fg="#00ffff",
    bg="#1e1e1e"
)
title_label.pack(pady=20)

# Status
status_label = tk.Label(
    root,
    text="Click the button and speak",
    font=("Segoe UI", 14),
    fg="white",
    bg="#1e1e1e"
)
status_label.pack(pady=20)

# Button
speak_button = tk.Button(
    root,
    text="🎤 Click to Speak",
    font=("Segoe UI", 14, "bold"),
    bg="#00c853",
    fg="black",
    padx=20,
    pady=10,
    command=record_and_predict
)
speak_button.pack(pady=20)

# Footer
footer_label = tk.Label(
    root,
    text="AI-based Speech Emotion Recognition",
    font=("Segoe UI", 10),
    fg="gray",
    bg="#1e1e1e"
)
footer_label.pack(side="bottom", pady=10)

root.mainloop()
