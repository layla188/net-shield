import os

import joblib
import pandas as pd

from sklearn.metrics import (
    classification_report,
    accuracy_score
)

from src.pipeline import NetShieldPipeline


if __name__ == "__main__":

    processed_path = (
        "data/processed/cleaned_unsw_nb15.parquet"
    )

    split_path = (
        "models/train_test_indices.joblib"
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

    print(
        "[INFO] Loading cleaned dataset..."
    )

    df = pd.read_parquet(
        processed_path
    )

    split_data = joblib.load(
        split_path
    )

    test_indices = split_data[
        "test_indices"
    ]

    test_df = df.loc[
        test_indices
    ].copy()

    print(
        f"[INFO] Loaded {len(test_df)} "
        "held-out test samples."
    )

    # --------------------------------------------------------
    # Pipeline
    # --------------------------------------------------------

    pipeline = NetShieldPipeline()

    print(
        "[PIPELINE] Running hierarchical inference "
        "on held-out test set..."
    )

    (
        final_preds,
        t1_preds,
        t1_probas
    ) = pipeline.predict(
        test_df
    )

    true_cats = (
        test_df["attack_cat"]
        .fillna("Normal")
        .astype(str)
        .values
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------

    print(
        "\n=========================================="
    )

    print(
        "      NETSHIELD END-TO-END EVALUATION"
    )

    print(
        "=========================================="
    )

    overall_acc = accuracy_score(
        true_cats,
        final_preds
    )

    print(
        "Hierarchical System Overall Accuracy: "
        f"{overall_acc:.4f} "
        f"({overall_acc * 100:.2f}%)\n"
    )

    report = classification_report(
        true_cats,
        final_preds,
        zero_division=0
    )

    print(
        "Detailed Final Classification Report:\n",
        report
    )

    output_dir = (
        "results/metrics"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    report_path = os.path.join(
        output_dir,
        "end_to_end_report.txt"
    )

    with open(
        report_path,
        "w"
    ) as f:

        f.write(
            "NETSHIELD END-TO-END EVALUATION\n"
        )

        f.write(
            "==========================================\n\n"
        )

        f.write(
            "Evaluation Set: Held-out Phase 5 test set\n"
        )

        f.write(
            f"Samples: {len(test_df)}\n"
        )

        f.write(
            f"Overall Accuracy: "
            f"{overall_acc:.4f}\n\n"
        )

        f.write(
            report
        )

    print(
        f"[SUCCESS] End-to-end report saved to: "
        f"{report_path}"
    )

    print(
        "\n=========================================="
    )

    print(
        "           PHASE 7 COMPLETE"
    )

    print(
        "=========================================="
    )