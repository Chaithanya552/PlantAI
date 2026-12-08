from __future__ import annotations

from model_pipeline import train_model


if __name__ == "__main__":
    payload = train_model()
    print(f"Model trained from {payload['source']} data.")
    print(f"Validation accuracy: {payload['accuracy']:.2%}")
    print(f"Saved to: models/plantcare_model.joblib")
