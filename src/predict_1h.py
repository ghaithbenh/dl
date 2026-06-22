from pathlib import Path
import argparse
import json

import joblib
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
BEST_MODEL_INFO_PATH = MODEL_DIR / "best_model_1h.json"


class EarlyAlertMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(1)


def parse_args():
    parser = argparse.ArgumentParser(description="Prediction avec le modele Early Alert entraine.")
    parser.add_argument("--gender", required=True, choices=["Male", "Female"])
    parser.add_argument("--age", required=True, type=int)
    parser.add_argument("--study-hours", required=True, type=float)
    parser.add_argument("--attendance-rate", required=True, type=float)
    parser.add_argument("--parent-education", required=True, choices=["High School", "Bachelor", "Master", "PhD"])
    parser.add_argument("--internet-access", required=True, choices=["Yes", "No"])
    parser.add_argument("--extracurricular", required=True, choices=["Yes", "No"])
    parser.add_argument("--previous-score", required=True, type=float)
    parser.add_argument("--sleep-hours", required=True, type=float)
    parser.add_argument("--tutoring-sessions", required=True, type=float)
    parser.add_argument("--assignment-completion-rate", required=True, type=float)
    parser.add_argument("--motivation-level", required=True, choices=["Low", "Medium", "High"])
    parser.add_argument(
        "--learning-style",
        required=True,
        choices=["Visual", "Reading/Writing", "Practical", "Mixed"],
    )
    return parser.parse_args()


def load_best_model():
    preprocessor = joblib.load(MODEL_DIR / "preprocessor_1h.joblib")

    if not BEST_MODEL_INFO_PATH.exists():
        checkpoint = torch.load(MODEL_DIR / "student_mlp_1h_best.pt", map_location="cpu")
        model = EarlyAlertMLP(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return {
            "name": "neural_network_mlp",
            "type": "torch",
            "model": model,
            "preprocessor": preprocessor,
            "threshold": float(checkpoint.get("threshold", 0.5)),
        }

    with open(BEST_MODEL_INFO_PATH, "r", encoding="utf-8") as file:
        best_model_info = json.load(file)

    model_path = ROOT / best_model_info["model_path"]
    if best_model_info["type"] == "torch":
        checkpoint = torch.load(model_path, map_location="cpu")
        model = EarlyAlertMLP(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    else:
        model = joblib.load(model_path)

    return {
        "name": best_model_info["best_model_name"],
        "type": best_model_info["type"],
        "model": model,
        "preprocessor": preprocessor,
        "threshold": float(best_model_info.get("threshold", 0.5)),
    }


def main() -> None:
    args = parse_args()
    best_model = load_best_model()

    student = pd.DataFrame(
        [
            {
                "gender": args.gender,
                "age": args.age,
                "study_hours_per_week": args.study_hours,
                "attendance_rate": args.attendance_rate,
                "parent_education_level": args.parent_education,
                "internet_access": args.internet_access,
                "extracurricular": args.extracurricular,
                "previous_score": args.previous_score,
                "sleep_hours": args.sleep_hours,
                "tutoring_sessions": args.tutoring_sessions,
                "assignment_completion_rate": args.assignment_completion_rate,
                "motivation_level": args.motivation_level,
                "learning_style": args.learning_style,
            }
        ]
    )

    prepared = best_model["preprocessor"].transform(student)
    if best_model["type"] == "torch":
        with torch.no_grad():
            probability = torch.sigmoid(
                best_model["model"](torch.tensor(prepared, dtype=torch.float32))
            ).item()
    else:
        probability = float(best_model["model"].predict_proba(prepared)[:, 1][0])

    threshold = best_model["threshold"]
    prediction = "Profil favorable" if probability >= threshold else "Alerte soutien"
    print(f"Modele utilise: {best_model['name']}")
    print(f"Prediction: {prediction}")
    print(f"Probabilite de reussite: {probability:.3f}")
    print(f"Seuil utilise: {threshold:.3f}")


if __name__ == "__main__":
    main()
