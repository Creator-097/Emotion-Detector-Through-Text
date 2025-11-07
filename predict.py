import joblib
import numpy as np


EMOTION_MAP = {
    0: "sadness",
    1: "joy",
    2: "unknown",
    3: "anger",
    4: "fear"
}

pipeline = joblib.load("models/emotion_pipeline.joblib")

while True:
    text = input("Enter a sentence: ")
    if text.strip() == "":
        break

    proba = pipeline.predict_proba([text])[0]
    label_index = np.argmax(proba)
    confidence = proba[label_index]

    emotion_name = EMOTION_MAP.get(label_index, "unknown")

    print(f"Predicted emotion: {emotion_name}  (confidence: {confidence:.2f})\n")
