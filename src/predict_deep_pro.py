from pathlib import Path
import argparse

import joblib
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


class ProfessionalStudentMLP(nn.Module):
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
    parser = argparse.ArgumentParser(
        description="Prediction avec le modele Deep Learning Pro."
    )
    parser.add_argument("--gender", required=True, choices=["Male", "Female"])
    parser.add_argument("--age", required=True, type=int)
    parser.add_argument("--study-hours", required=True, type=float)
    parser.add_argument("--attendance-rate", required=True, type=float)
    parser.add_argument(
        "--parent-education",
        required=True,
        choices=["High School", "Bachelor", "Master", "PhD"],
    )
    parser.add_argument("--internet-access", required=True, choices=["Yes", "No"])
    parser.add_argument("--extracurricular", required=True, choices=["Yes", "No"])
    parser.add_argument("--previous-score", required=True, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(MODEL_DIR / "student_mlp_deep_pro.pt", map_location="cpu")
    preprocessor = joblib.load(MODEL_DIR / "preprocessor_deep_pro.joblib")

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
            }
        ]
    )

    prepared = preprocessor.transform(student)
    model = ProfessionalStudentMLP(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.no_grad():
        probability = torch.sigmoid(
            model(torch.tensor(prepared, dtype=torch.float32))
        ).item()

    threshold = checkpoint["threshold"]
    prediction = "Reussite" if probability >= threshold else "Echec"
    print(f"Prediction: {prediction}")
    print(f"Probabilite de reussite: {probability:.3f}")
    print(f"Seuil utilise: {threshold:.3f}")


if __name__ == "__main__":
    main()
