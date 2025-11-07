import os
import joblib
import tkinter as tk
from tkinter import ttk, messagebox
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np


nltk_packages = ["punkt", "stopwords", "wordnet", "omw-1.4"]
for pkg in nltk_packages:
    try:
        nltk.data.find(pkg)
    except LookupError:
        nltk.download(pkg)

STOPWORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)

EMOTION_MAP = {
    "0": ("Sadness", "😢", "#6CB4EE"),
    "1": ("Joy", "😊", "#8BC34A"),
    "2": ("Unknown", "❓", "#BDBDBD"),
    "3": ("Anger", "😠", "#FF7043"),
    "4": ("Fear", "😨", "#9575CD"),
}


def normalize_label(lbl):
    lbl = str(lbl).lower()
    if lbl.startswith("label_"):
        lbl = lbl.replace("label_", "")
    return lbl


MODEL_PATH = "models/emotion_pipeline.joblib"
pipeline = joblib.load(MODEL_PATH)


class EmotionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Detection - Text Based")
        self.root.geometry("650x520")
        self.root.configure(bg="#F2F3F5")
        self.root.resizable(False, False)

     
        header = tk.Label(
            root,
            text="Emotion Detection From Text",
            font=("Segoe UI", 20, "bold"),
            bg="#4A90E2",
            fg="white",
            pady=12
        )
        header.pack(fill="x")

    
        tk.Label(
            root,
            text="Enter a Sentence:",
            font=("Segoe UI", 12),
            bg="#F2F3F5"
        ).pack(anchor="w", padx=20, pady=(15, 5))

        self.textbox = tk.Text(
            root, height=6, width=70, font=("Segoe UI", 11), bd=2, relief="solid"
        )
        self.textbox.pack(padx=20)

        button_frame = tk.Frame(root, bg="#F2F3F5")
        button_frame.pack(pady=20)

        style = ttk.Style()
        style.configure("TButton", font=("Segoe UI", 11), padding=6)

        ttk.Button(button_frame, text="Predict Emotion", command=self.predict).grid(row=0, column=0, padx=10)
        ttk.Button(button_frame, text="Clear", command=self.clear).grid(row=0, column=1, padx=10)
        ttk.Button(button_frame, text="Exit", command=root.destroy).grid(row=0, column=2, padx=10)

      
        self.result_frame = tk.Frame(root, bg="#FFFFFF", bd=2, relief="groove")
        self.result_frame.pack(pady=10, ipadx=10, ipady=10)

        self.result_label = tk.Label(
            self.result_frame,
            text="Emotion: —",
            font=("Segoe UI", 16, "bold"),
            bg="#FFFFFF"
        )
        self.result_label.pack(pady=5)

        self.emoji_label = tk.Label(
            self.result_frame,
            text="",
            font=("Segoe UI", 40),
            bg="#FFFFFF"
        )
        self.emoji_label.pack(pady=5)

        self.confidence_label = tk.Label(
            self.result_frame,
            text="Confidence: —",
            font=("Segoe UI", 12),
            bg="#FFFFFF"
        )
        self.confidence_label.pack()

    def predict(self):
        text = self.textbox.get("1.0", tk.END).strip()
        if not text:
            messagebox.showwarning("Input Needed", "Please enter a sentence.")
            return

        cleaned = clean_text(text)

        
        try:
            prob = pipeline.predict_proba([cleaned])[0]
            idx = np.argmax(prob)
            conf = prob[idx]
            raw_label = pipeline.classes_[idx]
        except:
            raw_label = pipeline.predict([cleaned])[0]
            conf = None

        numeric_label = normalize_label(raw_label)

        emotion_name, emoji, color = EMOTION_MAP.get(
            numeric_label, ("Unknown", "❓", "#BDBDBD")
        )

        self.result_frame.config(bg=color)
        self.result_label.config(text=f"Emotion: {emotion_name}", bg=color)
        self.emoji_label.config(text=emoji, bg=color)

        if conf is not None:
            self.confidence_label.config(text=f"Confidence: {conf:.2f}", bg=color)
        else:
            self.confidence_label.config(text="Confidence: N/A", bg=color)

    def clear(self):
        self.textbox.delete("1.0", tk.END)
        self.result_frame.config(bg="#FFFFFF")
        self.result_label.config(text="Emotion: —")
        self.emoji_label.config(text="")
        self.confidence_label.config(text="Confidence: —")



if __name__ == "__main__":
    root = tk.Tk()
    app = EmotionGUI(root)
    root.mainloop()
