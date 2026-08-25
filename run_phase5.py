import os

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from src.models import (
    prepare_features_tier1,
    fit_feature_encoder,
    transform_feature_encoder,
    train_tier1_model,
    evaluate_and_plot_tier1,
)


if __name__ == "__main__":

    processed_path = (
        "data/processed/cleaned_unsw_nb15.parquet"
    )

    if not os.path.exists(
        processed_path
    ):
        raise FileNotFoundError(
            "Run Phase 4 first!"
        )

    print(
        "[INFO] Loading cleaned dataset..."
    )

    df = pd.read_parquet(
        processed_path
    )

    print(
        "[INFO] Preparing raw Tier 1 features..."
    )

    X, y = prepare_features_tier1(
        df
    )

    print(
        "[INFO] Creating master Train/Test split..."
    )

    train_indices, test_indices = train_test_split(
        X.index,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train_raw = X.loc[
        train_indices
    ].copy()

    X_test_raw = X.loc[
        test_indices
    ].copy()

    y_train = y.loc[
        train_indices
    ]

    y_test = y.loc[
        test_indices
    ]

    print(
        "[INFO] Fitting feature encoder "
        "on TRAINING data only..."
    )

    X_train, feature_encoder, cat_cols = (
        fit_feature_encoder(
            X_train_raw
        )
    )

    print(
        "[INFO] Transforming test features..."
    )

    X_test = transform_feature_encoder(
        X_test_raw,
        feature_encoder,
        cat_cols
    )

    X_test = X_test[
        X_train.columns
    ]

    print(
        "[INFO] Training Tier 1..."
    )

    model = train_tier1_model(
        X_train,
        y_train
    )

    print(
        "[INFO] Evaluating Tier 1..."
    )

    evaluate_and_plot_tier1(
        model,
        X_test,
        y_test
    )

    models_dir = "models"

    os.makedirs(
        models_dir,
        exist_ok=True
    )

    model_path = os.path.join(
        models_dir,
        "tier1_xgboost.joblib"
    )

    encoder_path = os.path.join(
        models_dir,
        "feature_encoder.joblib"
    )

    columns_path = os.path.join(
        models_dir,
        "feature_columns.joblib"
    )

    split_path = os.path.join(
        models_dir,
        "train_test_indices.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    joblib.dump(
        {
            "encoder": feature_encoder,
            "cat_cols": cat_cols
        },
        encoder_path
    )

    joblib.dump(
        X_train.columns.tolist(),
        columns_path
    )

    joblib.dump(
        {
            "train_indices": train_indices,
            "test_indices": test_indices
        },
        split_path
    )

    print(
        f"\n[SUCCESS] Tier 1 model saved: "
        f"{model_path}"
    )

    print(
        f"[SUCCESS] Shared feature encoder saved: "
        f"{encoder_path}"
    )

    print(
        f"[SUCCESS] Feature columns saved: "
        f"{columns_path}"
    )

    print(
        f"[SUCCESS] Train/Test indices saved: "
        f"{split_path}"
    )

    print(
        "\n=========================================="
    )

    print(
        "           PHASE 5 COMPLETE"
    )

    print(
        "=========================================="
    )