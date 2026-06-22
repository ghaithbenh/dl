from http.server import BaseHTTPRequestHandler, HTTPServer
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs" / "training_1h"
MODEL_PATH = MODEL_DIR / "student_mlp_1h_best.pt"
LAST_MODEL_PATH = MODEL_DIR / "student_mlp_1h_last.pt"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor_1h.joblib"
HOST = "127.0.0.1"
PORT = 8000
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
    def __init__(self, input_dim):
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


def set_seed(seed=RANDOM_STATE):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_data():
    df = pd.read_csv(DATA_PATH)
    if "parent_education" in df.columns:
        df = df.rename(columns={"parent_education": "parent_education_level"})
    df["passed"] = (df["final_score"] >= 50).astype(int)
    return df


def build_preprocessor():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, FEATURE_COLUMNS


def predict_probabilities(model, features):
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(features, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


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
    plt.title("Early Alert Training - Courbe validation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_1h_history.png", dpi=180)
    plt.close()


def train_model(hours, batch_size, learning_rate, weight_decay, checkpoint_every):
    set_seed()
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    preprocessor, feature_columns = build_preprocessor()
    x = df[feature_columns]
    y = df["passed"].to_numpy()

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train_val
    )

    x_train = preprocessor.fit_transform(x_train)
    x_val = preprocessor.transform(x_val)
    x_test = preprocessor.transform(x_test)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = EarlyAlertMLP(input_dim=x_train.shape[1])
    positive_count = float(y_train.sum())
    negative_count = float(len(y_train) - y_train.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negative_count / positive_count]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=50)

    config = {
        "hours": hours,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "checkpoint_every": checkpoint_every,
    }
    start_time = time.time()
    max_seconds = hours * 3600
    epoch = 0
    best_val_f1 = -1.0
    history = []

    print(f"Training lance pendant {hours:.2f} heure(s) avec un seul modele.")

    while time.time() - start_time < max_seconds:
        epoch += 1
        model.train()
        train_loss = 0.0

        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_features)

        val_probabilities = predict_probabilities(model, x_val)
        val_metrics = calculate_metrics(y_val, val_probabilities)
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
            save_model(MODEL_PATH, model, x_train.shape[1], epoch, best_val_f1, config)

        if epoch % checkpoint_every == 0:
            save_model(LAST_MODEL_PATH, model, x_train.shape[1], epoch, best_val_f1, config)
            print(
                f"Epoch {epoch} | minutes {row['elapsed_minutes']:.1f} | "
                f"val_f1 {val_metrics['f1_score']:.3f} | best {best_val_f1:.3f}"
            )

    save_model(LAST_MODEL_PATH, model, x_train.shape[1], epoch, best_val_f1, config)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["state_dict"])
    test_metrics = calculate_metrics(y_test, predict_probabilities(model, x_test))

    results = {
        "requested_hours": hours,
        "epochs_completed": epoch,
        "best_validation_f1": best_val_f1,
        "test_metrics": test_metrics,
        "features_used": feature_columns,
        "excluded_columns": ["student_id", "final_score", "passed"],
        "target_rule": "passed = 1 si final_score >= 50, sinon 0",
        "config": config,
    }

    with open(OUTPUT_DIR / "metrics_1h.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    with open(OUTPUT_DIR / "history_1h.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    plot_history(history)

    print("Training termine.")
    print(f"Epochs termines: {epoch}")
    print(f"Best validation F1: {best_val_f1:.3f}")
    print(f"Test accuracy: {test_metrics['accuracy']:.3f}")
    print(f"Test F1-score: {test_metrics['f1_score']:.3f}")
    print(f"Test ROC-AUC: {test_metrics['roc_auc']:.3f}")


def load_trained_model():
    best_json_path = MODEL_DIR / "best_model_1h.json"
    if not best_json_path.exists():
        if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
            raise FileNotFoundError("Modele introuvable. Lance d'abord: python src/train.py")
        checkpoint = torch.load(MODEL_PATH, map_location="cpu")
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        model = EarlyAlertMLP(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        threshold = float(checkpoint.get("threshold", 0.5))
        return model, preprocessor, threshold, {"type": "torch", "best_model_name": "neural_network_mlp"}

    with open(best_json_path, 'r', encoding="utf-8") as f:
        best_info = json.load(f)

    model_path = ROOT / best_info["model_path"]
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    threshold = float(best_info.get("threshold", 0.5))

    if best_info["type"] == "sklearn":
        model = joblib.load(model_path)
        return model, preprocessor, threshold, best_info
    else:
        checkpoint = torch.load(model_path, map_location="cpu")
        model = EarlyAlertMLP(checkpoint["input_dim"])
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        return model, preprocessor, threshold, best_info


def predict_student(payload):
    model, preprocessor, threshold, best_info = load_trained_model()
    student = pd.DataFrame([payload])
    prepared = preprocessor.transform(student)

    if best_info["type"] == "sklearn":
        probability = float(model.predict_proba(prepared)[0, 1])
    else:
        with torch.no_grad():
            probability = float(torch.sigmoid(model(torch.tensor(prepared, dtype=torch.float32))).item())

    prediction = "Profil favorable" if probability >= threshold else "Alerte soutien"
    return {
        "prediction": prediction, 
        "probability": probability, 
        "threshold": threshold, 
        "model_name": best_info["best_model_name"]
    }


HTML = """
<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Assistant Early Alert | IA</title>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #f4f7f5;
      --surface: #ffffff;
      --border: #d7e1da;
      --text: #17231c;
      --muted: #667569;
      --primary: #0f766e;
      --primary-glow: rgba(15, 118, 110, 0.18);
      --success: #15803d;
      --danger: #b45309;
      --gradient: linear-gradient(135deg, #0f766e, #84cc16);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Outfit', sans-serif;
      background: linear-gradient(180deg, #eef7f1 0%, var(--bg) 100%);
      color: var(--text);
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
      padding: 20px;
    }
    main {
      width: 100%;
      max-width: 1100px;
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 32px;
    }
    section {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 32px;
      box-shadow: 0 18px 36px rgba(23,35,28,0.10);
      position: relative;
      overflow: hidden;
    }
    section::before {
      content: '';
      position: absolute;
      top: 0; left: 0; right: 0;
      height: 4px;
      background: var(--gradient);
      opacity: 0.8;
    }
    h1 {
      margin: 0 0 12px;
      font-size: 32px;
      font-weight: 800;
      background: var(--gradient);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    p { color: var(--muted); line-height: 1.6; margin: 0 0 24px; font-weight: 300; }
    form { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
    label { display: grid; gap: 8px; color: var(--muted); font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    input, select {
      width: 100%;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 16px;
      font-size: 16px;
      background: #fbfdfb;
      color: var(--text);
      outline: none;
      transition: all 0.3s ease;
      font-family: 'Outfit', sans-serif;
    }
    input:focus, select:focus { border-color: var(--primary); box-shadow: 0 0 0 3px var(--primary-glow); }
    button {
      grid-column: 1 / -1;
      border: none;
      border-radius: 10px;
      background: var(--gradient);
      color: white;
      padding: 16px;
      font-size: 16px;
      font-weight: 800;
      cursor: pointer;
      transition: all 0.3s ease;
      text-transform: uppercase;
      letter-spacing: 1px;
      box-shadow: 0 8px 20px rgba(15, 118, 110, 0.20);
    }
    button:hover { transform: translateY(-2px); box-shadow: 0 12px 25px rgba(15, 118, 110, 0.26); }
    button:active { transform: translateY(1px); }
    .badge {
      display: inline-flex;
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 13px;
      font-weight: 800;
      background: rgba(15, 118, 110, 0.10);
      color: var(--primary);
      border: 1px solid rgba(15, 118, 110, 0.20);
      text-transform: uppercase;
      letter-spacing: 1px;
      transition: all 0.3s ease;
    }
    .score { font-size: 56px; font-weight: 800; margin: 16px 0; transition: color 0.4s ease; text-transform: uppercase;}
    .success { color: var(--success); text-shadow: 0 0 20px rgba(16, 185, 129, 0.4); }
    .danger { color: var(--danger); text-shadow: 0 0 20px rgba(180, 83, 9, 0.25); }
    .meter { height: 16px; width: 100%; border-radius: 999px; background: #dbe7df; overflow: hidden; position: relative; }
    .meter span {
      display: block;
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--primary), var(--success));
      transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
      border-radius: 999px;
    }
    .meta { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 32px; }
    .meta div { background: #fbfdfb; border: 1px solid var(--border); border-radius: 12px; padding: 16px; transition: transform 0.3s ease; }
    .meta div:hover { transform: translateY(-2px); border-color: var(--primary); }
    .meta strong { display: block; font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 1px; margin-bottom: 8px; }
    .meta span { font-size: 24px; font-weight: 800; }
    @media (max-width: 900px) { main { grid-template-columns: 1fr; } form { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <main>
    <section>
      <h1>Assistant Early Alert</h1>
      <p>Entrez le profil de l'etudiant pour estimer sa probabilite de reussite et prioriser l'accompagnement.</p>
      <form id="student-form">
        <label>Genre <select name="gender"><option>Female</option><option>Male</option></select></label>
        <label>Âge <input name="age" type="number" value="18" min="10" max="30" required></label>
        <label>Heures d'étude / semaine <input name="study_hours_per_week" type="number" value="15" min="0" max="80" step="0.5" required></label>
        <label>Taux de présence (%) <input name="attendance_rate" type="number" value="82" min="0" max="100" step="0.1" required></label>
        <label>Éducation des parents <select name="parent_education_level"><option>Bachelor</option><option>High School</option><option>Master</option><option>PhD</option></select></label>
        <label>Accès Internet <select name="internet_access"><option>Yes</option><option>No</option></select></label>
        <label>Activité extrascolaire <select name="extracurricular"><option>No</option><option>Yes</option></select></label>
        <label>Score précédent <input name="previous_score" type="number" value="70" min="0" max="100" step="0.1" required></label>
        <label>Sommeil moyen <input name="sleep_hours" type="number" value="7" min="3" max="10" step="0.1" required></label>
        <label>Séances de tutorat <input name="tutoring_sessions" type="number" value="2" min="0" max="12" step="1" required></label>
        <label>Devoirs complétés (%) <input name="assignment_completion_rate" type="number" value="78" min="0" max="100" step="0.1" required></label>
        <label>Motivation <select name="motivation_level"><option>Medium</option><option>High</option><option>Low</option></select></label>
        <label>Style d'apprentissage <select name="learning_style"><option>Mixed</option><option>Visual</option><option>Reading/Writing</option><option>Practical</option></select></label>
        <button type="submit">Analyser le profil</button>
      </form>
    </section>
    <section>
      <span class="badge" id="model-badge">Modele dynamique</span>
      <p style="margin-top: 24px; font-weight:600; color:var(--muted); text-transform:uppercase; font-size:14px;">Priorite conseillee</p>
      <div id="prediction" class="score">---</div>
      <p style="margin-top: 32px; font-weight:600; color:var(--muted); text-transform:uppercase; font-size:14px;">Probabilité de réussite</p>
      <div class="meter"><span id="bar"></span></div>
      <div class="meta">
        <div><strong>Probabilite</strong><span id="probability">0%</span></div>
        <div><strong>Seuil</strong><span id="threshold">0.00</span></div>
      </div>
    </section>
  </main>
  <script>
    const form = document.querySelector("#student-form");
    const prediction = document.querySelector("#prediction");
    const probability = document.querySelector("#probability");
    const threshold = document.querySelector("#threshold");
    const bar = document.querySelector("#bar");
    const modelBadge = document.querySelector("#model-badge");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const data = Object.fromEntries(new FormData(form).entries());
      data.age = Number(data.age);
      data.study_hours_per_week = Number(data.study_hours_per_week);
      data.attendance_rate = Number(data.attendance_rate);
      data.previous_score = Number(data.previous_score);
      data.sleep_hours = Number(data.sleep_hours);
      data.tutoring_sessions = Number(data.tutoring_sessions);
      data.assignment_completion_rate = Number(data.assignment_completion_rate);

      prediction.textContent = "Analyse...";
      prediction.className = "score";
      bar.style.width = "0%";

      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data)
        });
        const result = await response.json();

        if (!response.ok) {
          prediction.textContent = result.error || "Erreur";
          prediction.className = "score danger";
          return;
        }

        modelBadge.textContent = "Modele : " + result.model_name;
        prediction.textContent = result.prediction;
        prediction.className = result.prediction === "Profil favorable" ? "score success" : "score danger";
        probability.textContent = `${(result.probability * 100).toFixed(1)}%`;
        threshold.textContent = result.threshold.toFixed(2);
        
        setTimeout(() => {
            bar.style.width = `${Math.round(result.probability * 100)}%`;
        }, 100);

      } catch (e) {
        prediction.textContent = "Erreur Serveur";
        prediction.className = "score danger";
      }
    });
  </script>
</body>
</html>
"""


class WebHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            self.send_response(404)
            self.end_headers()
            return

        body = HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/predict":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(content_length).decode("utf-8"))

        try:
            result = predict_student(payload)
            status = 200
        except Exception as exc:
            result = {"error": str(exc)}
            status = 400

        body = json.dumps(result).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def run_web():
    server = HTTPServer((HOST, PORT), WebHandler)
    print(f"Frontend lance: http://{HOST}:{PORT}")
    print("Appuie sur Ctrl+C pour arreter.")
    server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="Projet Deep Learning: train, predict, web.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Entrainer le modele pendant 1 heure par defaut.")
    train_parser.add_argument("--hours", type=float, default=1.0)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--weight-decay", type=float, default=0.0005)
    train_parser.add_argument("--checkpoint-every", type=int, default=100)

    predict_parser = subparsers.add_parser("predict", help="Predire la reussite d'un etudiant.")
    predict_parser.add_argument("--gender", required=True, choices=["Male", "Female"])
    predict_parser.add_argument("--age", required=True, type=int)
    predict_parser.add_argument("--study-hours", required=True, type=float)
    predict_parser.add_argument("--attendance-rate", required=True, type=float)
    predict_parser.add_argument("--parent-education", required=True, choices=["High School", "Bachelor", "Master", "PhD"])
    predict_parser.add_argument("--internet-access", required=True, choices=["Yes", "No"])
    predict_parser.add_argument("--extracurricular", required=True, choices=["Yes", "No"])
    predict_parser.add_argument("--previous-score", required=True, type=float)
    predict_parser.add_argument("--sleep-hours", required=True, type=float)
    predict_parser.add_argument("--tutoring-sessions", required=True, type=float)
    predict_parser.add_argument("--assignment-completion-rate", required=True, type=float)
    predict_parser.add_argument("--motivation-level", required=True, choices=["Low", "Medium", "High"])
    predict_parser.add_argument(
        "--learning-style",
        required=True,
        choices=["Visual", "Reading/Writing", "Practical", "Mixed"],
    )

    subparsers.add_parser("web", help="Lancer le frontend local.")
    args = parser.parse_args()

    if args.command == "train":
        train_model(args.hours, args.batch_size, args.learning_rate, args.weight_decay, args.checkpoint_every)
    elif args.command == "predict":
        payload = {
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
        result = predict_student(payload)
        print(f"Prediction: {result['prediction']}")
        print(f"Probabilite de reussite: {result['probability']:.3f}")
        print(f"Seuil utilise: {result['threshold']:.3f}")
    elif args.command == "web":
        run_web()


if __name__ == "__main__":
    main()
