import os

import joblib
import pandas as pd

from src.models import (
    prepare_features_tier2,
    transform_feature_encoder,
    train_tier2_model,
    evaluate_and_plot_tier2,
)


if __name__ == "__main__":

    processed_path = (
        "data/processed/cleaned_unsw_nb15.parquet"
    )

    split_path = (
        "models/train_test_indices.joblib"
    )

    encoder_path = (
        "models/feature_encoder.joblib"
    )

    columns_path = (
        "models/feature_columns.joblib"
    )

    if not os.path.exists(
        processed_path
    ):
        raise FileNotFoundError(
            "Run Phase 4 first!"
        )

    if not os.path.exists(
        split_path
    ):
        raise FileNotFoundError(
            "Run Phase 5 first!"
        )

    if not os.path.exists(
        encoder_path
    ):
        raise FileNotFoundError(
            "Run Phase 5 first!"
        )

    print(
        "[INFO] Loading cleaned dataset "
        "for Tier 2..."
    )

    df = pd.read_parquet(
        processed_path
    )

    split_data = joblib.load(
        split_path
    )

    train_indices = split_data[
        "train_indices"
    ]

    test_indices = split_data[
        "test_indices"
    ]

    feature_encoder_data = joblib.load(
        encoder_path
    )

    feature_encoder = feature_encoder_data[
        "encoder"
    ]

    cat_cols = feature_encoder_data[
        "cat_cols"
    ]

    feature_columns = joblib.load(
        columns_path
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Tier 2 train/test data comes from the SAME master split.
    # --------------------------------------------------------

    train_df = df.loc[
        train_indices
    ].copy()

    test_df = df.loc[
        test_indices
    ].copy()

    print(
        "[INFO] Preparing Tier 2 TRAIN attack traffic..."
    )

    X_train_raw, y_train, label_encoder = (
        prepare_features_tier2(
            train_df
        )
    )

    print(
        "[INFO] Preparing Tier 2 TEST attack traffic..."
    )

    X_test_raw, y_test, _ = (
        prepare_features_tier2(
            test_df
        )
    )

    print(
        "[INFO] Transforming Tier 2 features "
        "using the shared encoder..."
    )

    X_train = transform_feature_encoder(
        X_train_raw,
        feature_encoder,
        cat_cols
    )

    X_test = transform_feature_encoder(
        X_test_raw,
        feature_encoder,
        cat_cols
    )

    X_train = X_train[
        feature_columns
    ]

    X_test = X_test[
        feature_columns
    ]

    print(
        "[INFO] Training Tier 2..."
    )

    model = train_tier2_model(
        X_train,
        y_train
    )

    print(
        "[INFO] Evaluating Tier 2..."
    )

    evaluate_and_plot_tier2(
        model,
        X_test,
        y_test,
        label_encoder
    )

    models_dir = "models"

    os.makedirs(
        models_dir,
        exist_ok=True
    )

    model_path = os.path.join(
        models_dir,
        "tier2_xgboost.joblib"
    )

    label_encoder_path = os.path.join(
        models_dir,
        "label_encoder.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    joblib.dump(
        label_encoder,
        label_encoder_path
    )

    print(
        f"\n[SUCCESS] Tier 2 model saved: "
        f"{model_path}"
    )

    print(
        f"[SUCCESS] Label encoder saved: "
        f"{label_encoder_path}"
    )

    print(
        "\n=========================================="
    )

    print(
        "           PHASE 6 COMPLETE"
    )

    print(
        "=========================================="
    )