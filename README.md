# 🛡️ NetShield

### Hierarchical AI-Based Network Intrusion Detection System

NetShield is an end-to-end **Network Intrusion Detection System (NIDS)** that uses a hierarchical machine-learning architecture to detect malicious network traffic and identify its attack category.

Instead of using one multiclass model for every traffic sample, NetShield uses two specialized XGBoost classifiers:

1. **Tier 1 — Binary Classification:** determines whether network traffic is `Normal` or an `Attack`.
2. **Tier 2 — Multiclass Classification:** classifies detected attacks into their corresponding attack category.

The project is built around the **UNSW-NB15** dataset and includes data preprocessing, feature encoding, model training, evaluation, persisted model artifacts, and a Streamlit-based interactive dashboard.

---

## ✨ Key Features

* 🛡️ Hierarchical two-stage intrusion detection
* 🌲 XGBoost-based machine-learning classifiers
* 🔎 Binary detection: `Normal` vs `Attack`
* 🧩 Multiclass attack-category classification
* 🔄 End-to-end inference pipeline
* 🧹 Dataset preprocessing and cleaning
* 💾 Memory-efficient data processing
* 🔐 Training-time feature encoder persistence
* 📊 Accuracy, precision, recall, F1-score, and ROC-AUC evaluation
* 📈 Confusion-matrix generation
* 🖥️ Interactive Streamlit dashboard
* 🔍 Live Traffic Inspector for testing individual network samples
* 📦 Saved models and preprocessing artifacts for reproducible inference

---

## 🏗️ System Architecture

```text
                    ┌─────────────────────────┐
                    │   UNSW-NB15 Network     │
                    │       Traffic Data      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ Data Preprocessing &     │
                    │ Feature Preparation      │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │ Shared Feature Encoder  │
                    │ + Feature Alignment     │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │       Tier 1            │
                    │  XGBoost Binary Model   │
                    └────────────┬────────────┘
                                 │
                    ┌────────────┴────────────┐
                    │                         │
                 Normal                    Attack
                    │                         │
                    ▼                         ▼
              ┌───────────┐       ┌─────────────────────┐
              │   Safe    │       │       Tier 2        │
              │  Traffic  │       │ XGBoost Multiclass  │
              └───────────┘       └──────────┬──────────┘
                                             │
                                             ▼
                                  ┌─────────────────────┐
                                  │ Attack Category     │
                                  │ Classification      │
                                  └─────────────────────┘
```

### Why a hierarchical architecture?

The first model focuses on the simpler but critical question:

> **Is this traffic normal or malicious?**

Only traffic identified as an attack proceeds to the second stage.

This separates **attack detection** from **attack categorization**, allowing each model to specialize in its own task.

---

## 📊 Dataset

NetShield is developed using the **UNSW-NB15** network intrusion dataset.

The project expects the dataset and its feature metadata under:

```text
data/
├── raw/
│   └── NUSW-NB15_features.csv
│
└── processed/
    └── cleaned_unsw_nb15.parquet
```

> **Note:** The repository uses the filename `NUSW-NB15_features.csv` in the current Phase 1 script. Keep the filename/path consistent with the repository when running the preprocessing pipeline.

The dataset contains network-flow features used to distinguish normal traffic from malicious traffic and to identify different attack categories.

---

## 🔄 Machine Learning Pipeline

The complete workflow is organized into multiple phases.

### Phase 1 — Feature Metadata

`run_phase1.py`

Loads the feature-name metadata used by the preprocessing pipeline.

```bash
python run_phase1.py
```

---

### Phase 2–4 — Data Preparation

The preprocessing stages prepare the raw UNSW-NB15 data for model training.

The preprocessing code includes:

* feature preparation
* missing-value handling
* categorical-column handling
* numerical conversion
* datatype optimization
* generation of a cleaned Parquet dataset

The main preprocessing implementation is located in:

```text
src/data_loader.py
```

The processed dataset used by the training stages is:

```text
data/processed/cleaned_unsw_nb15.parquet
```

---

## 🌲 Tier 1 — Binary Attack Detection

Tier 1 is an **XGBoost binary classifier**.

Its target is:

```text
0 → Normal
1 → Attack
```

The model is trained using a stratified 80/20 train-test split with:

```text
random_state = 42
```

The feature encoder is fitted **only on the training data** and then applied to the test data. This prevents the preprocessing stage from learning categorical mappings from the held-out test set.

Run:

```bash
python run_phase5.py
```

This generates and saves:

```text
models/
├── tier1_xgboost.joblib
├── feature_encoder.joblib
├── feature_columns.joblib
└── train_test_indices.joblib
```

Tier 1 evaluation produces:

```text
results/
├── figures/
│   └── tier1_confusion_matrix.png
│
└── metrics/
    └── tier1_report.txt
```

The evaluation includes:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Classification report
* Confusion matrix

---

## 🧩 Tier 2 — Attack Classification

Tier 2 is an **XGBoost multiclass classifier**.

It operates on the attack samples and predicts the corresponding attack category.

The Tier 2 training stage reuses the train/test split and the feature encoder generated during Tier 1 training.

Run:

```bash
python run_phase6.py
```

The trained classifier is saved as:

```text
models/tier2_xgboost.joblib
```

Tier 2 evaluation generates:

```text
results/
├── figures/
│   └── tier2_confusion_matrix.png
│
└── metrics/
    └── tier2_report.txt
```

---

## 🔗 End-to-End Hierarchical Inference

After both models have been trained, Phase 7 evaluates the complete NetShield pipeline.

Run:

```bash
python run_phase7.py
```

The pipeline:

1. Loads the persisted preprocessing artifacts.
2. Loads the Tier 1 model.
3. Loads the Tier 2 model.
4. Processes the held-out test set.
5. Performs Tier 1 binary classification.
6. Sends detected attacks through Tier 2.
7. Produces the final attack-category predictions.
8. Evaluates the complete hierarchical system.

The main inference implementation is:

```text
src/pipeline.py
```

The `NetShieldPipeline` class loads:

```text
models/tier1_xgboost.joblib
models/tier2_xgboost.joblib
models/feature_encoder.joblib
models/label_encoder.joblib
models/feature_columns.joblib
```

This keeps inference consistent with the preprocessing and feature representation used during training.

---

## 📁 Project Structure

```text
net-shield/
│
├── app/
│   └── main.py
│       └── Streamlit dashboard and traffic inspector
│
├── data/
│   ├── raw/
│   │   └── UNSW-NB15 raw dataset / feature metadata
│   │
│   └── processed/
│       └── cleaned_unsw_nb15.parquet
│
├── models/
│   ├── feature_columns.joblib
│   ├── feature_encoder.joblib
│   ├── label_encoder.joblib
│   ├── tier1_xgboost.joblib
│   └── tier2_xgboost.joblib
│
├── results/
│   ├── figures/
│   │   ├── tier1_confusion_matrix.png
│   │   └── tier2_confusion_matrix.png
│   │
│   └── metrics/
│       ├── tier1_report.txt
│       ├── tier2_report.txt
│       └── end_to_end_report.txt
│
├── src/
│   ├── data_loader.py
│   ├── models.py
│   └── pipeline.py
│
├── requirements.txt
│
├── run_phase1.py
├── run_phase2.py
├── run_phase3.py
├── run_phase4.py
├── run_phase5.py
├── run_phase6.py
└── run_phase7.py
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/layla188/net-shield.git
cd net-shield
```

### 2. Create a virtual environment

#### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

#### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

The current project dependencies include:

* NumPy
* Pandas
* Scikit-learn
* XGBoost
* LightGBM
* imbalanced-learn
* Matplotlib
* Seaborn
* Joblib
* Streamlit
* ydata-profiling

---

## 🚀 Running NetShield

### Train the complete ML system

Run the project phases in order:

```bash
python run_phase1.py
python run_phase2.py
python run_phase3.py
python run_phase4.py
python run_phase5.py
python run_phase6.py
python run_phase7.py
```

The first four phases prepare the data, while Phases 5–7 train and evaluate the hierarchical machine-learning system.

> Phases 5 and 6 depend on artifacts generated by earlier phases. For example, Phase 5 requires the cleaned Parquet dataset, while Phase 6 requires the split and feature encoder generated by Phase 5.

---

## 🖥️ Streamlit Dashboard

NetShield includes an interactive Streamlit application.

Start it with:

```bash
python -m streamlit run app/main.py
```

Then open:

```text
http://localhost:8501
```

### Dashboard sections

The application currently provides two main views:

#### 📊 System Dashboard & Metrics

Displays:

* Tier 1 evaluation
* Tier 2 evaluation
* End-to-end system evaluation
* Tier 1 confusion matrix
* Tier 2 confusion matrix

The dashboard reads the generated evaluation artifacts from:

```text
results/metrics/
results/figures/
```

#### 🔍 Live Traffic Inspector

The Live Traffic Inspector allows network samples to be selected and passed through the NetShield inference pipeline.

It can be used to inspect:

* predicted traffic status
* attack category
* model confidence/probability information
* hierarchical classification behavior

---

## 📈 Evaluation

NetShield evaluates each stage independently and also evaluates the complete hierarchical pipeline.

### Tier 1

Binary classification metrics:

```text
Accuracy
Precision
Recall
F1-Score
ROC-AUC
```

### Tier 2

Multiclass classification metrics are generated through the project's evaluation pipeline.

### End-to-End

The complete system is evaluated using the held-out test samples after hierarchical inference.

All generated reports are stored under:

```text
results/metrics/
```

and visualization outputs under:

```text
results/figures/
```

> Evaluation results should be treated as reproducible outputs of the current training/data version. If the dataset, preprocessing logic, feature encoding, or model configuration changes, the reported metrics should be regenerated rather than copied from an older run.

---

## 🔐 Reproducibility

NetShield persists the preprocessing and model artifacts required for inference.

Important artifacts include:

```text
feature_encoder.joblib
feature_columns.joblib
label_encoder.joblib
tier1_xgboost.joblib
tier2_xgboost.joblib
train_test_indices.joblib
```

Persisting these artifacts ensures that inference uses the same feature representation and label mapping established during training.

The training scripts also use a fixed random seed for the train/test split and the Tier 1 XGBoost model.

---

## 🧠 Technologies

| Component             | Technology                 |
| --------------------- | -------------------------- |
| Programming Language  | Python                     |
| Data Processing       | Pandas, NumPy              |
| Machine Learning      | XGBoost, Scikit-learn      |
| Additional ML Tools   | LightGBM, imbalanced-learn |
| Model Persistence     | Joblib                     |
| Visualization         | Matplotlib, Seaborn        |
| Web Dashboard         | Streamlit                  |
| Dataset               | UNSW-NB15                  |
| Processed Data Format | Parquet                    |

---

## 📌 Important Notes

### Dataset availability

The project is designed around the UNSW-NB15 dataset. Make sure the required raw dataset files are available at the expected paths before running the preprocessing phases.

### Model artifacts

The repository currently contains trained model artifacts under:

```text
models/
```

If you retrain the models, these files may be replaced with newly generated versions.

### Evaluation results

Files under:

```text
results/
```

are generated outputs. They reflect the data and model configuration used for the corresponding training run.

### Feature consistency

The inference pipeline expects the input data to contain the features used during training. Missing required features can cause inference to fail.

---

## 🛠️ Troubleshooting

### `FileNotFoundError: Run Phase 4 first!`

This means the cleaned dataset has not been generated yet.

Make sure:

```text
data/processed/cleaned_unsw_nb15.parquet
```

exists before running Phase 5 or Phase 6.

---

### `FileNotFoundError: Run Phase 5 first!`

Phase 6 requires artifacts generated by Phase 5, including:

```text
models/train_test_indices.joblib
models/feature_encoder.joblib
models/feature_columns.joblib
```

Run:

```bash
python run_phase5.py
```

before Phase 6.

---

### Dashboard cannot find confusion matrices

Run the corresponding training/evaluation phase first:

```bash
python run_phase5.py
python run_phase6.py
```

The dashboard expects:

```text
results/figures/tier1_confusion_matrix.png
results/figures/tier2_confusion_matrix.png
```

---

## 🔬 Project Workflow

```text
Raw UNSW-NB15 Dataset
        │
        ▼
Feature Metadata
        │
        ▼
Data Cleaning & Preprocessing
        │
        ▼
Cleaned Parquet Dataset
        │
        ▼
Train/Test Split
        │
        ▼
Shared Feature Encoder
        │
        ├─────────────────────┐
        ▼                     ▼
   Tier 1 Model           Tier 2 Model
   Binary XGBoost         Multiclass XGBoost
        │                     │
        └──────────┬──────────┘
                   ▼
          Hierarchical Pipeline
                   │
                   ▼
          End-to-End Evaluation
                   │
                   ▼
            Streamlit Dashboard
```

---

## 🎯 Project Goal

NetShield demonstrates how a **hierarchical machine-learning architecture** can be applied to network intrusion detection by separating:

```text
Attack Detection
       ↓
Attack Classification
```

The project is intended as an experimental and educational NIDS implementation covering the complete ML lifecycle:

**data → preprocessing → training → evaluation → inference → visualization**

---

## 📚 Repository

**GitHub:**
https://github.com/layla188/net-shield

---

## 👤 Author

**layla188**

---

## 📄 License

No license file is currently included in the repository.

If you intend to distribute or accept external contributions to NetShield, consider adding an appropriate open-source license.
