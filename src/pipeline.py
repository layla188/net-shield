import os

import joblib
import numpy as np
import pandas as pd


class NetShieldPipeline:

    def __init__(
        self,
        tier1_path="models/tier1_xgboost.joblib",
        tier2_path="models/tier2_xgboost.joblib",
        feature_encoder_path="models/feature_encoder.joblib",
        label_encoder_path="models/label_encoder.joblib",
        feature_columns_path="models/feature_columns.joblib",
    ):

        print(
            "[PIPELINE] Loading NetShield "
            "trained models..."
        )

        if not os.path.exists(
            tier1_path
        ):
            raise FileNotFoundError(
                f"Missing Tier 1 model: {tier1_path}"
            )

        if not os.path.exists(
            tier2_path
        ):
            raise FileNotFoundError(
                f"Missing Tier 2 model: {tier2_path}"
            )

        if not os.path.exists(
            feature_encoder_path
        ):
            raise FileNotFoundError(
                f"Missing feature encoder: "
                f"{feature_encoder_path}"
            )

        if not os.path.exists(
            label_encoder_path
        ):
            raise FileNotFoundError(
                f"Missing label encoder: "
                f"{label_encoder_path}"
            )

        self.tier1_model = joblib.load(
            tier1_path
        )

        self.tier2_model = joblib.load(
            tier2_path
        )

        encoder_data = joblib.load(
            feature_encoder_path
        )

        self.feature_encoder = encoder_data[
            "encoder"
        ]

        self.cat_cols = encoder_data[
            "cat_cols"
        ]

        self.label_encoder = joblib.load(
            label_encoder_path
        )

        self.feature_columns = joblib.load(
            feature_columns_path
        )

        print(
            "[PIPELINE] Models and encoders "
            "loaded successfully."
        )

    # ========================================================
    # RAW FEATURES
    # ========================================================

    def _prepare_raw_features(
        self,
        df
    ):
        """
        Remove target columns only.

        NO categorical encoding happens here.
        """

        return df.drop(
            columns=[
                "label",
                "attack_cat"
            ],
            errors="ignore"
        ).copy()

    # ========================================================
    # ENCODE FEATURES
    # ========================================================

    def _prepare_features(
        self,
        df
    ):
        """
        Apply the exact feature encoding learned
        during training.
        """

        X = self._prepare_raw_features(
            df
        )

        missing_columns = [
            col
            for col in self.feature_columns
            if col not in X.columns
        ]

        if missing_columns:
            raise ValueError(
                "Input is missing required feature "
                f"columns: {missing_columns}"
            )

        X = X[
            self.feature_columns
        ].copy()

        if self.cat_cols:

            missing_cat_cols = [
                col
                for col in self.cat_cols
                if col not in X.columns
            ]

            if missing_cat_cols:
                raise ValueError(
                    "Input is missing categorical "
                    f"columns: {missing_cat_cols}"
                )

            X[
                self.cat_cols
            ] = self.feature_encoder.transform(
                X[self.cat_cols]
            )

        return X

    # ========================================================
    # PREDICTION
    # ========================================================

    def predict(
        self,
        df
    ):
        """
        Hierarchical prediction:

            Tier 1:
                Normal / Attack

            Tier 2:
                Attack category
        """

        if not isinstance(
            df,
            pd.DataFrame
        ):
            raise TypeError(
                "predict() expects a pandas DataFrame."
            )

        if len(df) == 0:
            return (
                np.array([], dtype=object),
                np.array([], dtype=int),
                np.array([], dtype=float)
            )

        # ----------------------------------------------------
        # Prepare once using the shared encoder
        # ----------------------------------------------------

        X = self._prepare_features(
            df
        )

        # ----------------------------------------------------
        # Tier 1
        # ----------------------------------------------------

        print(
            "[PIPELINE] Running Tier 1..."
        )

        t1_preds = self.tier1_model.predict(
            X
        )

        t1_probas = (
            self.tier1_model.predict_proba(
                X
            )[:, 1]
        )

        final_predictions = np.array(
            ["Normal"] * len(df),
            dtype=object
        )

        # ----------------------------------------------------
        # Tier 2
        # ----------------------------------------------------

        attack_indices = np.where(
            t1_preds == 1
        )[0]

        if len(attack_indices) > 0:

            print(
                "[PIPELINE] Running Tier 2 for "
                f"{len(attack_indices)} attack samples..."
            )

            X_attack = X.iloc[
                attack_indices
            ]

            t2_preds_encoded = (
                self.tier2_model.predict(
                    X_attack
                )
            )

            t2_preds_encoded = (
                t2_preds_encoded.astype(int)
            )

            t2_preds_labels = (
                self.label_encoder.inverse_transform(
                    t2_preds_encoded
                )
            )

            final_predictions[
                attack_indices
            ] = t2_preds_labels

        return (
            final_predictions,
            t1_preds,
            t1_probas
        )