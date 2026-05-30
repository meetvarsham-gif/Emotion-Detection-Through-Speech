import os
import librosa
import numpy as np
import pandas as pd

DATA_PATH = "data"

emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

    mfccs = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sample_rate).T, axis=0)
    mel = np.mean(librosa.feature.melspectrogram(y=audio, sr=sample_rate).T, axis=0)

    return np.hstack([mfccs, chroma, mel])


features = []
labels = []

for actor in os.listdir(DATA_PATH):
    actor_path = os.path.join(DATA_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):
        if file.endswith(".wav"):
            emotion_code = file.split("-")[2]
            emotion = emotion_map[emotion_code]

            file_path = os.path.join(actor_path, file)
            feature_vector = extract_features(file_path)

            features.append(feature_vector)
            labels.append(emotion)

print("Total samples:", len(features))

X = np.array(features)
y = np.array(labels)

df = pd.DataFrame(X)
df["emotion"] = y

df.to_csv("emotion_features.csv", index=False)

print("✅ Dataset prepared and saved as emotion_features.csv")
