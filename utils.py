import librosa
import numpy as np
import os

def extract_features(file_path):
    """
    Extracts audio features from a .wav file:
    - MFCC
    - Chroma
    - Mel Spectrogram
    """

    try:
        # Load audio
        audio, sample_rate = librosa.load(
            file_path,
            duration=3,
            offset=0.5
        )

        # 1️⃣ MFCC (40 coefficients)
        mfcc = np.mean(
            librosa.feature.mfcc(
                y=audio,
                sr=sample_rate,
                n_mfcc=40
            ).T,
            axis=0
        )

        # 2️⃣ Chroma
        chroma = np.mean(
            librosa.feature.chroma_stft(
                y=audio,
                sr=sample_rate
            ).T,
            axis=0
        )

        # 3️⃣ Mel Spectrogram
        mel = np.mean(
            librosa.feature.melspectrogram(
                y=audio,
                sr=sample_rate
            ).T,
            axis=0
        )

        # Combine all features into one vector
        features = np.hstack((mfcc, chroma, mel))
        return features

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


def load_dataset(dataset_path):
    """
    Loads dataset and extracts features + labels
    """

    features = []
    labels = []

    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)

                # RAVDESS emotion label from filename
                emotion = file.split("-")[2]

                feature_vector = extract_features(file_path)

                if feature_vector is not None:
                    features.append(feature_vector)
                    labels.append(emotion)

    return np.array(features), np.array(labels)
