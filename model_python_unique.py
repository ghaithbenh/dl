#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Prediction de la Reussite Academique - Pipeline Unifié de Machine Learning
Ce script regroupe le prétraitement des données, l'entraînement d'un réseau
de neurones (MLP) sous PyTorch, la comparaison avec Random Forest, l'évaluation,
la prédiction CLI et une interface Web locale.
"""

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
import seaborn as sns
import torch
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Configuration des chemins d'accès par rapport au dossier racine
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "student_performance.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
RANDOM_STATE = 42

# --- Définition des Architectures Neurales ---

class StudentMLP(nn.Module):
    """Architecture MLP simple à 64 -> 32 neurones."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        return self.network(features).squeeze(1)


class StudentSuccessMLP(nn.Module):
    """Architecture MLP professionnelle avec Batch Normalization et Dropout."""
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

# Aliases de compatibilité pour le chargement des checkpoints
ProfessionalStudentMLP = StudentSuccessMLP


# --- Utilitaires et Fonctions Core ---

def set_seed(seed: int = RANDOM_STATE) -> None:
    """Fixe la graine aléatoire pour la reproductibilité."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_data() -> pd.DataFrame:
    """Charge et nettoie les données étudiantes."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset introuvable à {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    if "parent_education" in df.columns:
        df = df.rename(columns={"parent_education": "parent_education_level"})
    # Recalcul de la cible passed selon la règle métier
    df["passed"] = (df["final_score"] >= 50).astype(int)
    return df


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    """Construit le ColumnTransformer pour normaliser et encoder les variables."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def predict_probabilities(model: nn.Module, features) -> pd.Series:
    """Prédit les probabilités d'appartenance à la classe positive (Passed)."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(features, dtype=torch.float32))
        return torch.sigmoid(logits).numpy()


def choose_best_threshold(y_val, val_probabilities) -> float:
    """Détermine le seuil optimal maximisant le F1-score sur le set de validation."""
    precision, recall, thresholds = precision_recall_curve(y_val, val_probabilities)
    f1_scores = (2 * precision * recall) / (precision + recall + 1e-8)
    best_idx = int(f1_scores[:-1].argmax())
    return float(thresholds[best_idx])


def calculate_metrics(y_true, probabilities, threshold: float) -> dict:
    """Calcule l'ensemble des métriques d'évaluation sur les prédictions."""
    predictions = (probabilities >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(y_true, predictions, zero_division=0),
    }


def save_checkpoint(path: Path, model: nn.Module, input_dim: int, threshold: float, config: dict) -> None:
    """Sauvegarde le checkpoint du modèle de façon sécurisée et atomique."""
    payload = {
        "input_dim": input_dim,
        "state_dict": model.state_dict(),
        "threshold": threshold,
        "architecture": "StudentSuccessMLP",
        "config": config,
    }
    temp_path = path.with_name(f"{path.stem}.tmp.{os.getpid()}.pt")
    try:
        torch.save(payload, temp_path)
        os.replace(temp_path, path)
    except Exception as exc:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        print(f"Erreur lors de la sauvegarde du modèle : {exc}")


# --- Commandes principales ---

def run_train(args):
    """Entraîne le MLP et le Random Forest, évalue les performances et génère des graphiques."""
    set_seed()
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    numeric_features = ["age", "study_hours_per_week", "attendance_rate", "previous_score"]
    categorical_features = ["gender", "parent_education_level", "internet_access", "extracurricular"]
    feature_columns = numeric_features + categorical_features

    print("Chargement des données...")
    df = load_data()

    x = df[feature_columns]
    y = df["passed"].to_numpy()

    # Découpage du dataset en train (64%), val (16%), test (20%)
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=0.20, random_state=RANDOM_STATE, stratify=y_train_val
    )

    print("Prétraitement des données...")
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    x_train_prepared = preprocessor.fit_transform(x_train)
    x_val_prepared = preprocessor.transform(x_val)
    x_test_prepared = preprocessor.transform(x_test)

    # Sauvegarde du pipeline de transformation
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor_unique.joblib")

    # Datasets et Loaders PyTorch
    train_dataset = TensorDataset(
        torch.tensor(x_train_prepared, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # Initialisation du modèle
    model = StudentSuccessMLP(input_dim=x_train_prepared.shape[1])
    
    # Gestion du déséquilibre de classes
    pos_count = float(y_train.sum())
    neg_count = float(len(y_train) - y_train.sum())
    pos_weight = torch.tensor([neg_count / pos_count])
    
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=25)

    # Variables de suivi de l'entraînement
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []
    
    x_val_tensor = torch.tensor(x_val_prepared, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val, dtype=torch.float32)

    start_time = time.time()
    max_seconds = args.duration * 3600 if args.duration > 0 else float("inf")

    print("Début de l'entraînement du réseau de neurones...")
    
    epoch = 0
    while True:
        epoch += 1
        
        # Arrêt basé sur la durée si spécifié
        if args.duration > 0 and (time.time() - start_time) >= max_seconds:
            print(f"Limite de temps atteinte ({args.duration} heure(s)). Fin de l'apprentissage.")
            break
            
        model.train()
        train_loss = 0.0
        for batch_features, batch_labels in train_loader:
            optimizer.zero_grad()
            logits = model(batch_features)
            loss = loss_fn(logits, batch_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_features)

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_tensor)
            val_loss = loss_fn(val_logits, y_val_tensor).item()
            val_probs = torch.sigmoid(val_logits).numpy()

        val_preds = (val_probs >= 0.5).astype(int)
        val_acc = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, zero_division=0)

        scheduler.step(val_loss)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss / len(y_train),
            "val_loss": val_loss,
            "val_accuracy": float(val_acc),
            "val_f1": float(val_f1),
            "learning_rate": optimizer.param_groups[0]["lr"],
        })

        # Early stopping logic
        if val_loss < best_val_loss - 0.0001:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if args.duration == 0 and epoch >= args.epochs:
            break

        if args.duration == 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping déclenché à l'epoch {epoch} (meilleure perte val : {best_val_loss:.4f})")
            break

        if epoch % 50 == 0:
            print(f"Epoch {epoch:4d} | Train Loss: {train_loss/len(y_train):.4f} | Val Loss: {val_loss:.4f} | Val F1: {val_f1:.3f}")

    # Restauration du meilleur modèle
    if best_state is not None:
        model.load_state_dict(best_state)

    # Calcul du seuil optimal et évaluation finale
    val_probabilities = predict_probabilities(model, x_val_prepared)
    best_threshold = choose_best_threshold(y_val, val_probabilities)
    
    test_probabilities = predict_probabilities(model, x_test_prepared)
    mlp_metrics = calculate_metrics(y_test, test_probabilities, best_threshold)
    
    # Entraînement d'un modèle classique (Random Forest) pour comparaison
    print("Entraînement de la Random Forest de référence...")
    rf_model = RandomForestClassifier(n_estimators=250, random_state=RANDOM_STATE, class_weight="balanced")
    rf_model.fit(x_train_prepared, y_train)
    rf_probs = rf_model.predict_proba(x_test_prepared)[:, 1]
    rf_metrics = calculate_metrics(y_test, rf_probs, 0.5)

    # Sauvegarde des modèles
    save_checkpoint(MODEL_DIR / "student_mlp_unique.pt", model, x_train_prepared.shape[1], best_threshold, vars(args))
    joblib.dump(rf_model, MODEL_DIR / "random_forest_unique.joblib")

    # Graphiques d'analyse
    print("Génération des visualisations...")
    history_df = pd.DataFrame(history)
    
    # Courbe d'apprentissage
    plt.figure(figsize=(8, 4))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Courbe d'apprentissage du MLP")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_curve_unique.png", dpi=150)
    plt.close()

    # Courbe ROC
    fpr, tpr, _ = roc_curve(y_test, test_probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"MLP (AUC = {mlp_metrics['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Courbe ROC - Modèle MLP Unique")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "roc_curve_unique.png", dpi=150)
    plt.close()

    # Matrice de confusion
    preds = (test_probabilities >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Échec", "Réussite"], yticklabels=["Échec", "Réussite"])
    plt.xlabel("Prédiction")
    plt.ylabel("Vrai label")
    plt.title("Matrice de Confusion - MLP Unique")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix_unique.png", dpi=150)
    plt.close()

    # Sauvegarde des métriques au format JSON
    metrics = {
        "dataset_rows": len(df),
        "epochs_trained": epoch,
        "mlp_unique": mlp_metrics,
        "random_forest_unique": rf_metrics,
    }
    with open(OUTPUT_DIR / "metrics_unique.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\nEntraînement terminé avec succès !")
    print(f"MLP Accuracy  : {mlp_metrics['accuracy']:.3f}")
    print(f"MLP F1-score  : {mlp_metrics['f1_score']:.3f}")
    print(f"MLP ROC AUC   : {mlp_metrics['roc_auc']:.3f}")
    print(f"Seuil Optimal : {best_threshold:.3f}")


def run_predict(args):
    """Charge le modèle et prédit le résultat pour un étudiant spécifique."""
    checkpoint_path = MODEL_DIR / "student_mlp_unique.pt"
    preprocessor_path = MODEL_DIR / "preprocessor_unique.joblib"

    if not checkpoint_path.exists() or not preprocessor_path.exists():
        raise FileNotFoundError("Modèles introuvables. Veuillez d'abord exécuter l'entraînement : 'python model_python_unique.py train'")

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    preprocessor = joblib.load(preprocessor_path)

    student = pd.DataFrame([{
        "gender": args.gender,
        "age": args.age,
        "study_hours_per_week": args.study_hours,
        "attendance_rate": args.attendance_rate,
        "parent_education_level": args.parent_education,
        "internet_access": args.internet_access,
        "extracurricular": args.extracurricular,
        "previous_score": args.previous_score,
    }])

    prepared = preprocessor.transform(student)
    model = StudentSuccessMLP(checkpoint["input_dim"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(prepared, dtype=torch.float32))).item()

    threshold = checkpoint.get("threshold", 0.5)
    prediction = "Réussite" if prob >= threshold else "Échec"

    print("\n--- RÉSULTAT DE LA PRÉDICTION ---")
    print(f"Probabilité de réussite : {prob * 100:.1f}%")
    print(f"Décision finale         : {prediction} (Seuil utilisé : {threshold:.3f})")


# --- Partie Web App (Serveur HTTP Natif) ---

HTML_TEMPLATE = """
<!doctype html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prédiction Réussite Académique</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --text: #f8fafc;
      --muted: #94a3b8;
      --line: #334155;
      --primary: #3b82f6;
      --primary-dark: #2563eb;
      --success: #10b981;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: 'Outfit', sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    main {
      width: min(1100px, calc(100% - 32px));
      margin: 40px auto;
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 32px;
      align-items: start;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 32px;
      box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
    }
    h1 {
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
      background: linear-gradient(135deg, #3b82f6, #8b5cf6);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    p {
      color: var(--muted);
      line-height: 1.6;
      margin: 0 0 24px;
    }
    form {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 20px;
    }
    label {
      display: grid;
      gap: 8px;
      color: var(--muted);
      font-size: 14px;
      font-weight: 600;
    }
    input, select {
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px 16px;
      font-size: 15px;
      background: #0f172a;
      color: var(--text);
      outline: none;
      transition: border-color 0.2s;
    }
    input:focus, select:focus {
      border-color: var(--primary);
    }
    button {
      grid-column: 1 / -1;
      border: 0;
      border-radius: 8px;
      background: linear-gradient(135deg, var(--primary), #6366f1);
      color: white;
      padding: 14px 20px;
      font-size: 16px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.1s;
    }
    button:hover {
      transform: translateY(-1px);
    }
    button:active {
      transform: translateY(1px);
    }
    .result {
      display: grid;
      gap: 24px;
    }
    .badge {
      display: inline-flex;
      width: fit-content;
      border-radius: 999px;
      padding: 6px 14px;
      font-size: 13px;
      font-weight: 700;
      background: rgba(59, 130, 246, 0.1);
      color: #60a5fa;
      border: 1px solid rgba(59, 130, 246, 0.2);
    }
    .score {
      font-size: 40px;
      font-weight: 800;
      margin-top: 8px;
    }
    .success { color: var(--success); }
    .danger { color: var(--danger); }
    .meter {
      height: 14px;
      width: 100%;
      overflow: hidden;
      border-radius: 999px;
      background: #334155;
    }
    .meter span {
      display: block;
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, var(--primary), var(--success));
      transition: width 0.4s ease;
    }
    .meta {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 16px;
      margin-top: 12px;
    }
    .meta div {
      background: #0f172a;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 16px;
    }
    .meta strong {
      display: block;
      font-size: 12px;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 1px;
      margin-bottom: 6px;
    }
    .meta span {
      font-size: 18px;
      font-weight: 700;
    }
    @media (max-width: 820px) {
      main { grid-template-columns: 1fr; }
      form { grid-template-columns: 1fr; }
    }
  </style>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&display=swap" rel="stylesheet">
</head>
<body>
  <main>
    <section>
      <h1>Prédiction de la réussite</h1>
      <p>Entrez les détails de l'étudiant pour prédire sa probabilité de validation de l'examen.</p>
      <form id="student-form">
        <label>Genre
          <select name="gender">
            <option>Female</option>
            <option>Male</option>
          </select>
        </label>
        <label>Âge
          <input name="age" type="number" value="18" min="10" max="30" required>
        </label>
        <label>Heures d'étude par semaine
          <input name="study_hours_per_week" type="number" value="15" min="0" max="80" step="0.5" required>
        </label>
        <label>Taux de présence
          <input name="attendance_rate" type="number" value="82" min="0" max="100" step="0.1" required>
        </label>
        <label>Éducation des parents
          <select name="parent_education_level">
            <option>Bachelor</option>
            <option>High School</option>
            <option>Master</option>
            <option>PhD</option>
          </select>
        </label>
        <label>Accès Internet
          <select name="internet_access">
            <option>Yes</option>
            <option>No</option>
          </select>
        </label>
        <label>Activité extrascolaire
          <select name="extracurricular">
            <option>No</option>
            <option>Yes</option>
          </select>
        </label>
        <label>Score précédent
          <input name="previous_score" type="number" value="70" min="0" max="100" step="0.1" required>
        </label>
        <button type="submit">Lancer l'analyse</button>
      </form>
    </section>
    <section class="result">
      <span class="badge">Modèle MLP Unifié</span>
      <div>
        <p>Décision du modèle</p>
        <div id="prediction" class="score">En attente...</div>
      </div>
      <div>
        <p>Probabilité de validation</p>
        <div class="meter"><span id="bar"></span></div>
      </div>
      <div class="meta">
        <div><strong>Probabilité</strong><span id="probability">-</span></div>
        <div><strong>Seuil</strong><span id="threshold">-</span></div>
      </div>
    </section>
  </main>
  <script>
    const form = document.querySelector("#student-form");
    const prediction = document.querySelector("#prediction");
    const probability = document.querySelector("#probability");
    const threshold = document.querySelector("#threshold");
    const bar = document.querySelector("#bar");

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const data = Object.fromEntries(new FormData(form).entries());
      data.age = Number(data.age);
      data.study_hours_per_week = Number(data.study_hours_per_week);
      data.attendance_rate = Number(data.attendance_rate);
      data.previous_score = Number(data.previous_score);

      prediction.textContent = "Calcul en cours...";
      prediction.className = "score";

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

        prediction.textContent = result.prediction;
        prediction.className = result.prediction === "Réussite" ? "score success" : "score danger";
        probability.textContent = `${(result.probability * 100).toFixed(1)}%`;
        threshold.textContent = result.threshold.toFixed(3);
        bar.style.width = `${Math.round(result.probability * 100)}%`;
      } catch (err) {
        prediction.textContent = "Erreur de connexion";
        prediction.className = "score danger";
      }
    });
  </script>
</body>
</html>
"""


class WebAppHandler(BaseHTTPRequestHandler):
    """Gestionnaire de requêtes HTTP pour le frontend et l'API de prédiction."""
    
    def log_message(self, format, *args):
        # Désactiver les logs par défaut sur stdout pour un affichage propre
        return

    def do_GET(self):
        if self.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        body = HTML_TEMPLATE.encode("utf-8")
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
        post_data = self.rfile.read(content_length)
        payload = json.loads(post_data.decode("utf-8"))

        try:
            checkpoint_path = MODEL_DIR / "student_mlp_unique.pt"
            preprocessor_path = MODEL_DIR / "preprocessor_unique.joblib"

            if not checkpoint_path.exists() or not preprocessor_path.exists():
                raise FileNotFoundError("Modèles non trouvés. Lancez l'entraînement d'abord.")

            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            preprocessor = joblib.load(preprocessor_path)

            student = pd.DataFrame([payload])
            prepared = preprocessor.transform(student)

            model = StudentSuccessMLP(checkpoint["input_dim"])
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()

            with torch.no_grad():
                prob = torch.sigmoid(model(torch.tensor(prepared, dtype=torch.float32))).item()

            threshold = checkpoint.get("threshold", 0.5)
            prediction = "Réussite" if prob >= threshold else "Échec"

            response_data = {
                "prediction": prediction,
                "probability": prob,
                "threshold": threshold
            }
            status = 200
        except Exception as exc:
            response_data = {"error": str(exc)}
            status = 400

        body = json.dumps(response_data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_web(args):
    """Démarre le serveur Web de prédiction."""
    # Vérification que le modèle est entraîné
    checkpoint_path = MODEL_DIR / "student_mlp_unique.pt"
    if not checkpoint_path.exists():
        print("Avertissement: Aucun modèle unique détecté. L'application Web risque d'échouer.")
        print("Veuillez lancer d'abord : python model_python_unique.py train")
        
    server = HTTPServer(("127.0.0.1", args.port), WebAppHandler)
    print(f"\nFrontend démarré: http://127.0.0.1:{args.port}")
    print("Appuyez sur Ctrl+C pour arrêter le serveur.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServeur arrêté par l'utilisateur.")


# --- Point d'entrée du Script (Argparse) ---

def main():
    parser = argparse.ArgumentParser(description="Pipeline Unifié d'Apprentissage Profond et Application Web")
    subparsers = parser.add_subparsers(dest="command", required=True, help="Sous-commande à exécuter")

    # Commande 'train'
    train_parser = subparsers.add_parser("train", help="Entraîne le réseau de neurones et évalue ses performances")
    train_parser.add_argument("--epochs", type=int, default=1000, help="Nombre maximal d'epochs")
    train_parser.add_argument("--lr", type=float, default=0.001, help="Taux d'apprentissage initial")
    train_parser.add_argument("--batch-size", type=int, default=32, help="Taille des mini-batchs")
    train_parser.add_argument("--weight-decay", type=float, default=0.0005, help="Régularisation L2")
    train_parser.add_argument("--patience", type=int, default=120, help="Patience pour l'early stopping")
    train_parser.add_argument("--duration", type=float, default=0.0, help="Durée de l'entraînement en heures (prioritaire sur les epochs si > 0)")

    # Commande 'predict'
    predict_parser = subparsers.add_parser("predict", help="Prédit le résultat d'un étudiant")
    predict_parser.add_argument("--gender", required=True, choices=["Male", "Female"])
    predict_parser.add_argument("--age", required=True, type=int)
    predict_parser.add_argument("--study-hours", required=True, type=float)
    predict_parser.add_argument("--attendance-rate", required=True, type=float)
    predict_parser.add_argument("--parent-education", required=True, choices=["High School", "Bachelor", "Master", "PhD", "None"])
    predict_parser.add_argument("--internet-access", required=True, choices=["Yes", "No"])
    predict_parser.add_argument("--extracurricular", required=True, choices=["Yes", "No"])
    predict_parser.add_argument("--previous-score", required=True, type=float)

    # Commande 'web'
    web_parser = subparsers.add_parser("web", help="Lance l'interface Web interactive")
    web_parser.add_argument("--port", type=int, default=8000, help="Port d'écoute du serveur local")

    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
    elif args.command == "predict":
        run_predict(args)
    elif args.command == "web":
        run_web(args)


if __name__ == "__main__":
    main()
