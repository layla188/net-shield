import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


# ============================================================
# COMMON FEATURE PREPARATION
# ============================================================

def prepare_raw_features(df):
    """
    Remove target columns without performing any encoding.
    """

    return df.drop(
        columns=["label", "attack_cat"],
        errors="ignore"
    ).copy()


def fit_feature_encoder(X_train):
    """
    Fit the feature encoder ONLY on training data.

    Unknown categories at inference/test time are encoded as -1.
    """

    X_train = X_train.copy()

    cat_cols = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    encoder = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    if cat_cols:
        X_train[cat_cols] = encoder.fit_transform(
            X_train[cat_cols]
        )

    return X_train, encoder, cat_cols


def transform_feature_encoder(
    X,
    encoder,
    cat_cols
):
    """
    Transform data using an already-fitted feature encoder.
    """

    X = X.copy()

    if cat_cols:
        missing_cols = [
            col
            for col in cat_cols
            if col not in X.columns
        ]

        if missing_cols:
            raise ValueError(
                "Missing categorical columns: "
                f"{missing_cols}"
            )

        X[cat_cols] = encoder.transform(
            X[cat_cols]
        )

    return X


# ============================================================
# TIER 1
# ============================================================

def prepare_features_tier1(df):
    """
    Prepare raw Tier 1 features and binary target.

    No categorical encoding is performed here.
    """

    X = prepare_raw_features(df)
    y = df["label"].copy()

    return X, y


def train_tier1_model(
    X_train,
    y_train
):
    """
    Train Tier 1 binary XGBoost classifier.
    """

    print(
        "[TRAINING] Training Tier 1 "
        "XGBoost Binary Classifier..."
    )

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        objective="binary:logistic"
    )

    model.fit(
        X_train,
        y_train
    )

    return model


def evaluate_and_plot_tier1(
    model,
    X_test,
    y_test,
    output_dir="results"
):
    """
    Evaluate Tier 1.
    """

    os.makedirs(
        os.path.join(
            output_dir,
            "figures"
        ),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(
            output_dir,
            "metrics"
        ),
        exist_ok=True
    )

    print(
        "[EVALUATION] Generating Tier 1 predictions..."
    )

    y_pred = model.predict(X_test)

    y_proba = model.predict_proba(
        X_test
    )[:, 1]

    acc = accuracy_score(
        y_test,
        y_pred
    )

    prec = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    rec = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    auc = roc_auc_score(
        y_test,
        y_proba
    )

    metrics_str = f"""
==========================================
TIER 1 BINARY CLASSIFICATION METRICS
==========================================

Accuracy  : {acc:.4f} ({acc * 100:.2f}%)
Precision : {prec:.4f}
Recall    : {rec:.4f}
F1-Score  : {f1:.4f}
ROC-AUC   : {auc:.4f}

==========================================
"""

    print(metrics_str)

    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    report_path = os.path.join(
        output_dir,
        "metrics",
        "tier1_report.txt"
    )

    with open(
        report_path,
        "w"
    ) as f:
        f.write(
            metrics_str
            + "\n\n"
            + report
        )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    plt.figure(
        figsize=(6, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "Normal",
            "Attack"
        ],
        yticklabels=[
            "Normal",
            "Attack"
        ]
    )

    plt.title(
        "Tier 1: Confusion Matrix "
        "(Normal vs Attack)",
        fontsize=12,
        fontweight="bold"
    )

    plt.xlabel(
        "Predicted Label"
    )

    plt.ylabel(
        "True Label"
    )

    plt.tight_layout()

    cm_path = os.path.join(
        output_dir,
        "figures",
        "tier1_confusion_matrix.png"
    )

    plt.savefig(
        cm_path,
        dpi=300
    )

    plt.close()

    print(
        f"[INFO] Tier 1 Confusion Matrix saved to: "
        f"{cm_path}"
    )


# ============================================================
# TIER 2
# ============================================================

def prepare_features_tier2(df):
    """
    Prepare raw Tier 2 features.

    IMPORTANT:
    The caller must provide ONLY the training/test partition
    that belongs to the corresponding Tier 1 split.

    This function does NOT encode categorical features.
    """

    attack_df = df[
        df["label"] == 1
    ].copy()

    attack_df = attack_df[
        attack_df["attack_cat"] != "Normal"
    ]

    X = attack_df.drop(
        columns=[
            "label",
            "attack_cat"
        ],
        errors="ignore"
    ).copy()

    le = LabelEncoder()

    y = le.fit_transform(
        attack_df["attack_cat"]
    )

    return (
        X,
        y,
        le
    )


def train_tier2_model(
    X_train,
    y_train
):
    """
    Train Tier 2 multiclass XGBoost classifier.
    """

    print(
        "[TRAINING] Training Tier 2 "
        "XGBoost Multiclass Classifier..."
    )

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        objective="multi:softprob"
    )

    model.fit(
        X_train,
        y_train
    )

    return model


def evaluate_and_plot_tier2(
    model,
    X_test,
    y_test,
    label_encoder,
    output_dir="results"
):
    """
    Evaluate Tier 2.
    """

    os.makedirs(
        os.path.join(
            output_dir,
            "figures"
        ),
        exist_ok=True
    )

    os.makedirs(
        os.path.join(
            output_dir,
            "metrics"
        ),
        exist_ok=True
    )

    print(
        "[EVALUATION] Generating Tier 2 predictions..."
    )

    y_pred = model.predict(
        X_test
    )

    classes = label_encoder.classes_

    labels = np.arange(
        len(classes)
    )

    acc = accuracy_score(
        y_test,
        y_pred
    )

    f1_macro = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1_weighted = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    metrics_str = f"""
==========================================
TIER 2 MULTICLASS CLASSIFICATION METRICS
==========================================

Overall Accuracy : {acc:.4f} ({acc * 100:.2f}%)
Macro F1-Score   : {f1_macro:.4f}
Weighted F1-Score: {f1_weighted:.4f}

==========================================
"""

    print(metrics_str)

    report = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=classes,
        zero_division=0
    )

    print(
        "Detailed Classification Report:\n",
        report
    )

    report_path = os.path.join(
        output_dir,
        "metrics",
        "tier2_report.txt"
    )

    with open(
        report_path,
        "w"
    ) as f:
        f.write(
            metrics_str
            + "\n\n"
            + report
        )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=labels
    )

    plt.figure(
        figsize=(10, 8)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Oranges",
        xticklabels=classes,
        yticklabels=classes
    )

    plt.title(
        "Tier 2: Confusion Matrix "
        "(Attack Categories)",
        fontsize=12,
        fontweight="bold"
    )

    plt.xlabel(
        "Predicted Category"
    )

    plt.ylabel(
        "True Category"
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    cm_path = os.path.join(
        output_dir,
        "figures",
        "tier2_confusion_matrix.png"
    )

    plt.savefig(
        cm_path,
        dpi=300
    )

    plt.close()

    print(
        f"[INFO] Tier 2 Confusion Matrix saved to: "
        f"{cm_path}"
    )