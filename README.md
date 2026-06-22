# Academic Early Alert System

A machine learning pipeline that predicts student success probability and flags at-risk profiles for early intervention. Combines deep learning (PyTorch MLP) with classical baselines (Logistic Regression, Random Forest), and ships with both a built-in web dashboard and a Streamlit app for interactive predictions.

---

## Features

- **Multi-model training** — PyTorch MLP, Logistic Regression, and Random Forest trained and compared automatically
- **Best model selection** — picks the top performer by F1-score and ROC-AUC on the test set
- **Class imbalance handling** — weighted BCEWithLogitsLoss and balanced class weights
- **Flexible training** — time-based (`--hours`) or epoch-based with early stopping
- **Preprocessing pipeline** — StandardScaler for numerics, OneHotEncoder for categoricals, persisted via joblib
- **Interactive web UI** — custom HTTP server with a responsive dashboard (`http://127.0.0.1:8000`)
- **Streamlit app** — alternative UI with model metrics sidebar and student profile form
- **CLI predictions** — predict a single student's outcome from the command line
- **Training visualizations** — loss curves, ROC curves, confusion matrices, and correlation heatmaps

---

## Project Structure

```
EXAMA/
├── main.py                    # Entry point: train, predict, web commands
├── model_python_unique.py     # Unified pipeline (MLP + RF + web UI)
├── streamlit_app.py           # Streamlit dashboard
├── requirements.txt           # Python dependencies
├── data/
│   └── student_performance.csv
├── models/
│   ├── student_mlp_1h_best.pt         # Best MLP checkpoint
│   ├── student_mlp_1h_last.pt         # Latest MLP checkpoint
│   ├── student_mlp_deep_pro.pt        # Professional MLP variant
│   ├── student_mlp_4h_best.pt         # 4-hour training variant
│   ├── logistic_regression_1h.joblib
│   ├── random_forest_1h.joblib
│   ├── preprocessor_1h.joblib         # Fitted ColumnTransformer
│   ├── preprocessor_deep_pro.joblib
│   └── best_model_1h.json             # Best model metadata
├── outputs/
│   ├── training_1h/                   # 1h training logs & plots
│   ├── training_4h/                   # 4h training logs & plots
│   ├── deep_pro/                      # Deep pro model outputs
│   ├── correlation_heatmap.png
│   ├── feature_importance.csv
│   └── target_distribution.png
└── src/
    ├── train.py               # Standalone training script (1h mode)
    ├── predict.py             # Standalone prediction (1h model)
    ├── predict_1h.py          # Prediction helper
    ├── predict_deep_pro.py    # Prediction for deep pro model
    └── web_app.py             # Web app launcher
```

---

## Input Features

| Feature | Type | Description |
|---|---|---|
| `age` | Numeric | Student age |
| `study_hours_per_week` | Numeric | Weekly study hours |
| `attendance_rate` | Numeric | Attendance percentage (0–100) |
| `previous_score` | Numeric | Prior exam score (0–100) |
| `sleep_hours` | Numeric | Average nightly sleep |
| `tutoring_sessions` | Numeric | Number of tutoring sessions |
| `assignment_completion_rate` | Numeric | Assignment completion percentage (0–100) |
| `gender` | Categorical | Male / Female |
| `parent_education_level` | Categorical | High School / Bachelor / Master / PhD |
| `internet_access` | Categorical | Yes / No |
| `extracurricular` | Categorical | Yes / No |
| `motivation_level` | Categorical | Low / Medium / High |
| `learning_style` | Categorical | Visual / Reading/Writing / Practical / Mixed |

**Target:** `passed = 1` if `final_score >= 50`, else `0`.

---

## Installation

```bash
# Clone the repository
git clone <repo-url>
cd EXAMA

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

- `pandas` — data manipulation
- `scikit-learn` — preprocessing, classical models, metrics
- `torch` — PyTorch for deep learning
- `matplotlib` / `seaborn` — visualization
- `joblib` — model serialization
- `streamlit` — interactive dashboard

---

## Usage

### Train

```bash
# Train using the main entry point (1 hour by default)
python main.py train --hours 1.0

# Train with custom hyperparameters
python main.py train --hours 0.5 --batch-size 64 --learning-rate 0.0005 --weight-decay 0.001

# Quick test run (~1 minute)
python main.py train --hours 0.016

# Train using the unified pipeline (epoch-based with early stopping)
python model_python_unique.py train --epochs 1000 --patience 120
```

### Predict (CLI)

```bash
python main.py predict \
  --gender Male \
  --age 20 \
  --study-hours 12 \
  --attendance-rate 75 \
  --parent-education Bachelor \
  --internet-access Yes \
  --extracurricular No \
  --previous-score 65 \
  --sleep-hours 6.5 \
  --tutoring-sessions 1 \
  --assignment-completion-rate 80 \
  --motivation-level Medium \
  --learning-style Visual
```

### Web Dashboard

```bash
# Built-in HTTP server
python main.py web
# Open http://127.0.0.1:8000

# Streamlit app
streamlit run streamlit_app.py
```

---

## Model Architecture

### EarlyAlertMLP / StudentSuccessMLP

```
Linear(input_dim → 128) → BatchNorm → ReLU → Dropout(0.30)
Linear(128 → 64)        → BatchNorm → ReLU → Dropout(0.20)
Linear(64 → 32)         → ReLU      → Dropout(0.10)
Linear(32 → 1)          → raw logits
```

- **Loss:** BCEWithLogitsLoss with class-weighted `pos_weight`
- **Optimizer:** AdamW with configurable learning rate and weight decay
- **Scheduler:** ReduceLROnPlateau (monitors validation F1-score)
- **Threshold:** 0.5 default, or optimal threshold via precision-recall curve

---

## Evaluation Metrics

Models are evaluated on accuracy, precision, recall, F1-score, and ROC-AUC. The best model is automatically selected based on the highest test F1-score, with ROC-AUC and accuracy as tiebreakers.

All metrics and training history are saved as JSON in `outputs/`.

---

## License

This project is available for educational and research purposes.
