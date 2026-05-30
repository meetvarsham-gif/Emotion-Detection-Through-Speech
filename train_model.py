import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier

from utils import extract_features

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "data"   # folder where RAVDESS audio is stored
FEATURES_CSV = "emotion_features.csv"

# -----------------------------
# STEP 1: LOAD / CREATE FEATURES
# -----------------------------
if not os.path.exists(FEATURES_CSV):
    print("Extracting features from audio files...")

    features = []
    labels = []

    for root, _, files in os.walk(DATASET_PATH):
        for file in files:
            if file.endswith(".wav"):
                file_path = os.path.join(root, file)

                # Emotion label from RAVDESS filename
                emotion = file.split("-")[2]

                feature_vector = extract_features(file_path)
                if feature_vector is not None:
                    features.append(feature_vector)
                    labels.append(emotion)

    df = pd.DataFrame(features)
    df["emotion"] = labels
    df.to_csv(FEATURES_CSV, index=False)

    print("emotion_features.csv created")

else:
    print("Loading existing emotion_features.csv")
    df = pd.read_csv(FEATURES_CSV)

# -----------------------------
# STEP 2: PREPARE DATA
# -----------------------------
X = df.drop("emotion", axis=1).values
y = df["emotion"].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# STEP 3: TRAIN / TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_encoded,
    test_size=0.25,
    random_state=42,
    stratify=y_encoded
)

# -----------------------------
# STEP 4: MODEL (ROBUST & STABLE)
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# -----------------------------
# STEP 5: EVALUATION
# -----------------------------
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# -----------------------------
# STEP 6: SAVE MODEL FILES
# -----------------------------
joblib.dump(model, "emotion_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel training completed!")
print("Files saved:")
print("- emotion_model.pkl")
print("- scaler.pkl")
print("- label_encoder.pkl")
