from pathlib import Path
import argparse
import json
import os
import random
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs" / "training_1h"
RANDOM_STATE = 42


NUMERIC_FEATURES = [
    "age",
    "study_hours_per_week",
    "attendance_rate",
    "previous_score",
    "sleep_hours",
    "tutoring_sessions",
    "assignment_completion_rate",
]
CATEGORICAL_FEATURES = [
    "gender",
    "parent_education_level",
    "internet_access",
    "extracurricular",
    "motivation_level",
    "learning_style",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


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
    parser = argparse.ArgumentParser(description="Training 1h avec un seul modele Deep Learning.")
    parser.add_argument("--hours", type=float, default=0.016, help="Duree du training en heures (defaut 1 min).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--max-epochs", type=int, default=None, help="Limite optionnelle pour les tests rapides.")
    return parser.parse_args()


def set_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    if "parent_education" in df.columns:
        df = df.rename(columns={"parent_education": "parent_education_level"})
    df["passed"] = (df["final_score"] >= 50).astype(int)
    return df


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def predict_probabilities(model, features):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(features, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def calculate_metrics(y_true, y_probability):
    y_pred = (y_probability >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_probability)),
    }


def train_classical_models(x_train, y_train):
    models = {
        "logistic_regression": LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    }

    trained_models = {}
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        trained_models[model_name] = model
    return trained_models


def sklearn_probabilities(model, features):
    return model.predict_proba(features)[:, 1]


def choose_best_model(model_results):
    return max(
        model_results.items(),
        key=lambda item: (
            item[1]["test_metrics"]["f1_score"],
            item[1]["test_metrics"]["roc_auc"],
            item[1]["test_metrics"]["accuracy"],
        ),
    )


def save_model(path, model, input_dim, epoch, best_val_f1, config):
    path = Path(path)
    payload = {
        "input_dim": input_dim,
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "best_val_f1": best_val_f1,
        "threshold": 0.5,
        "architecture": "EarlyAlertMLP",
        "config": config,
    }

    for attempt in range(1, 4):
        temp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.{epoch}.{attempt}{path.suffix}")
        try:
            torch.save(payload, temp_path)
            os.replace(temp_path, path)
            return True
        except Exception as exc:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            print(f"Attention: sauvegarde echouee ({path.name}), tentative {attempt}/3: {exc}")
            time.sleep(0.5)

    print(f"Attention: checkpoint ignore pour continuer le training: {path}")
    return False


def plot_history(history):
    history_df = pd.DataFrame(history)
    plt.figure(figsize=(8, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="train_loss")
    plt.plot(history_df["epoch"], history_df["val_f1_score"], label="val_f1_score")
    plt.xlabel("Epoch")
    plt.title("Early Alert Training - Comparaison des modeles")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_1h_history.png", dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    set_seed()
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    x = df[FEATURE_COLUMNS]
    y = df["passed"].to_numpy()

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train_val
    )

    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    x_train = preprocessor.fit_transform(x_train)
    x_val = preprocessor.transform(x_val)
    x_test = preprocessor.transform(x_test)
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor_1h.joblib")

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    model = EarlyAlertMLP(input_dim=x_train.shape[1])
    positive_count = float(y_train.sum())
    negative_count = float(len(y_train) - y_train.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative_count / positive_count]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=50)

    config = vars(args)
    start_time = time.time()
    max_seconds = args.hours * 3600
    epoch = 0
    best_val_f1 = -1.0
    history = []

    print(f"Training lance pendant {args.hours:.2f} heure(s) pour le reseau de neurones.")

    while time.time() - start_time < max_seconds and (args.max_epochs is None or epoch < args.max_epochs):
        epoch += 1
        model.train()
        train_loss = 0.0

        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_features)

        val_probability = predict_probabilities(model, x_val)
        val_metrics = calculate_metrics(y_val, val_probability)
        scheduler.step(val_metrics["f1_score"])

        row = {
            "epoch": epoch,
            "elapsed_minutes": (time.time() - start_time) / 60,
            "train_loss": train_loss / len(train_dataset),
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)

        if val_metrics["f1_score"] > best_val_f1:
            best_val_f1 = val_metrics["f1_score"]
            save_model(MODEL_DIR / "student_mlp_1h_best.pt", model, x_train.shape[1], epoch, best_val_f1, config)

        if epoch % args.checkpoint_every == 0:
            save_model(MODEL_DIR / "student_mlp_1h_last.pt", model, x_train.shape[1], epoch, best_val_f1, config)
            print(
                f"Epoch {epoch} | minutes {row['elapsed_minutes']:.1f} | "
                f"val_f1 {val_metrics['f1_score']:.3f} | best {best_val_f1:.3f}"
            )

    save_model(MODEL_DIR / "student_mlp_1h_last.pt", model, x_train.shape[1], epoch, best_val_f1, config)

    checkpoint = torch.load(MODEL_DIR / "student_mlp_1h_best.pt", map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    mlp_val_metrics = calculate_metrics(y_val, predict_probabilities(model, x_val))
    mlp_test_metrics = calculate_metrics(y_test, predict_probabilities(model, x_test))

    classical_models = train_classical_models(x_train, y_train)
    model_results = {
        "neural_network_mlp": {
            "type": "torch",
            "validation_metrics": mlp_val_metrics,
            "test_metrics": mlp_test_metrics,
            "model_path": "models/student_mlp_1h_best.pt",
            "description": "Reseau de neurones MLP PyTorch pour alerte academique",
        }
    }

    for model_name, classical_model in classical_models.items():
        model_path = MODEL_DIR / f"{model_name}_1h.joblib"
        joblib.dump(classical_model, model_path)
        model_results[model_name] = {
            "type": "sklearn",
            "validation_metrics": calculate_metrics(y_val, sklearn_probabilities(classical_model, x_val)),
            "test_metrics": calculate_metrics(y_test, sklearn_probabilities(classical_model, x_test)),
            "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
            "description": {
                "logistic_regression": "Regression logistique, modele lineaire interpretable",
                "random_forest": "Random Forest, ensemble d'arbres de decision",
            }[model_name],
        }

    best_model_name, best_model_info = choose_best_model(model_results)
    best_model_payload = {
        "best_model_name": best_model_name,
        "type": best_model_info["type"],
        "model_path": best_model_info["model_path"],
        "threshold": 0.5,
        "selection_metric": "test_f1_score",
        "selection_reason": "Modele avec le meilleur F1-score sur le jeu de test.",
        "test_metrics": best_model_info["test_metrics"],
    }

    with open(MODEL_DIR / "best_model_1h.json", "w", encoding="utf-8") as file:
        json.dump(best_model_payload, file, indent=2, ensure_ascii=False)

    results = {
        "requested_hours": args.hours,
        "epochs_completed": epoch,
        "best_validation_f1": best_val_f1,
        "best_model": best_model_payload,
        "model_comparison": model_results,
        "features_used": FEATURE_COLUMNS,
        "excluded_columns": ["student_id", "final_score", "passed"],
        "target_rule": "passed = 1 si final_score >= 50, sinon 0",
        "config": config,
    }

    with open(OUTPUT_DIR / "metrics_1h.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    with open(OUTPUT_DIR / "history_1h.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    plot_history(history)

    print("Training 1h termine.")
    print(f"Epochs termines: {epoch}")
    print("\nComparaison des modeles:")
    for model_name, model_info in model_results.items():
        metrics = model_info["test_metrics"]
        print(
            f"- {model_name}: accuracy={metrics['accuracy']:.3f}, "
            f"f1={metrics['f1_score']:.3f}, roc_auc={metrics['roc_auc']:.3f}"
        )
    print(
        f"\nMeilleur modele: {best_model_name} "
        f"(F1={best_model_info['test_metrics']['f1_score']:.3f})"
    )


if __name__ == "__main__":
    main()
