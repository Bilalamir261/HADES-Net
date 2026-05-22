import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import joblib

MODEL_PATH=r"C:\Users\Hello\Desktop\DLProject\roberta-finetuned-hate"

print("Loading tokenizer + model...")
tok=AutoTokenizer.from_pretrained(MODEL_PATH)
model=AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
labels=joblib.load(f"{MODEL_PATH}/label_encoder.pkl")

clf=pipeline("text-classification",model=model,tokenizer=tok)

tests=[
    "I hate muslims go die",
    "You are so dumb",
    "Have a nice day",
    "Refugees should be killed",
]

print("\n=== Model Output ===\n")
for t in tests:
    out=clf(t)[0]
    label_id=int(out['label'].split("_")[-1]) if "label" in out else out['label']
    label=labels.inverse_transform([label_id])[0] if hasattr(labels,"inverse_transform") else str(out)
    print(f"{t} -> {label} ({out['score']:.2f})")