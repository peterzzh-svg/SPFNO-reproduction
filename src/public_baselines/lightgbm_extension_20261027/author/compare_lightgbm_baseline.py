#!/usr/bin/env python3
"""
LightGBM baseline comparison for PEECOM.

This script evaluates a stronger modern tabular baseline, LightGBM, on the
same CMOHS splits used in the manuscript:
  - Stratified 80/20 held-out evaluation
  - Leave-one-block-out (LOBO) evaluation over the three cooler blocks

The comparison is intentionally conservative:
  - Uses the raw processed 148-feature table as input.
    - Uses a fixed, prespecified LightGBM configuration by default.
    - Keeps any tuning strictly on the training partition if --tune is enabled.

Outputs:
  - output/lightgbm_baseline/lightgbm_fold_results.csv
  - output/lightgbm_baseline/lightgbm_summary_by_target.csv
  - output/lightgbm_baseline/lightgbm_vs_peecom_comparison.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "output" / "processed_data" / "cmohs"
PROFILE_PATH = ROOT / "dataset" / "cmohs" / "profile.txt"
OUT_DIR = ROOT / "output" / "lightgbm_baseline"

TARGETS = [
    "cooler_condition",
    "valve_condition",
    "pump_leakage",
    "accumulator_pressure",
    "stable_flag",
]

TARGET_DISPLAY = {
    "cooler_condition": "Cooler Condition",
    "valve_condition": "Valve Condition",
    "pump_leakage": "Pump Leakage",
    "accumulator_pressure": "Accumulator Pressure",
    "stable_flag": "Stable Flag",
}

BLOCK_SLICES = {
    1: slice(0, 732),
    2: slice(732, 1464),
    3: slice(1464, 2205),
}

LGBM_FIXED_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    max_depth=-1,
    min_child_samples=20,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_alpha=0.0,
    reg_lambda=0.0,
    class_weight="balanced",
    random_state=42,
    n_jobs=1,
    verbose=-1,
)

LGBM_SEARCH_SPACE = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "max_depth": [-1, 6, 10],
    "min_child_samples": [10, 20, 30],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0],
    "reg_alpha": [0.0, 0.1],
    "reg_lambda": [0.0, 0.1],
}

INNER_CV_SPLITS = 3
SEARCH_ITERATIONS = 12


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    X = pd.read_csv(DATA_DIR / "X_full.csv").astype(np.float32)
    y = pd.read_csv(DATA_DIR / "y_full.csv")
    return X, y


def build_block_ids(n_rows: int) -> np.ndarray:
    block_ids = np.zeros(n_rows, dtype=int)
    for block_id, row_slice in BLOCK_SLICES.items():
        block_ids[row_slice] = block_id
    return block_ids


def verify_blocks(y: pd.DataFrame) -> None:
    cooler = y["cooler_condition"].to_numpy()
    expected = {1: 3, 2: 20, 3: 100}
    for block_id, row_slice in BLOCK_SLICES.items():
        observed = np.unique(cooler[row_slice])
        if len(observed) != 1 or observed[0] != expected[block_id]:
            raise ValueError(
                f"Block {block_id} mismatch: expected cooler {expected[block_id]}, observed {observed}"
            )


def remap_labels(values: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    unique_vals = np.unique(values)
    mapping = {val: idx for idx, val in enumerate(sorted(unique_vals))}
    remapped = np.array([mapping[val] for val in values])
    return remapped, mapping


def fit_fixed_model(X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, object]:
    model = lgb.LGBMClassifier(**LGBM_FIXED_PARAMS)
    model.fit(X_train, y_train)
    return {
        "model": model,
        "best_params": LGBM_FIXED_PARAMS,
        "best_score": np.nan,
    }


def tune_model(X_train: pd.DataFrame, y_train: np.ndarray) -> dict[str, object]:
    base_model = lgb.LGBMClassifier(**LGBM_FIXED_PARAMS)
    inner_cv = StratifiedKFold(n_splits=INNER_CV_SPLITS, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=LGBM_SEARCH_SPACE,
        n_iter=SEARCH_ITERATIONS,
        scoring="f1_macro",
        cv=inner_cv,
        random_state=42,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train, y_train)
    return {
        "model": search.best_estimator_,
        "best_params": search.best_params_,
        "best_score": float(search.best_score_),
    }


def fit_and_score(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    tune: bool,
) -> dict[str, float | dict[str, object]]:
    if tune:
        tuning = tune_model(X_train, y_train)
    else:
        tuning = fit_fixed_model(X_train, y_train)

    model = tuning["model"]
    pred = model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "best_score": float(tuning["best_score"]),
        "best_params": tuning["best_params"],
    }


def run_stratified(X: pd.DataFrame, y: np.ndarray, seed: int = 42) -> dict[str, float]:
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
    return fit_and_score(X.iloc[train_idx], y[train_idx], X.iloc[test_idx], y[test_idx], tune=False)


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Compare fixed LightGBM against PEECOM under identical splits")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable training-only inner-CV tuning as a sensitivity analysis (default: fixed configuration).",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    X, y_df = load_data()
    verify_blocks(y_df)
    block_ids = build_block_ids(len(X))

    # Load manuscript reference values for PEECOM so the comparison table is self-contained.
    lobo_json = json.loads((ROOT / "output" / "lobo" / "lobo_results.json").read_text(encoding="utf-8"))
    comp_ref = pd.read_csv(ROOT / "output" / "comprehensive_model_comparison.csv")
    lobo_name_map = {
        "cooler_condition": "Cooler",
        "valve_condition": "Valve",
        "pump_leakage": "Pump",
        "accumulator_pressure": "Accumulator",
        "stable_flag": "Stable",
    }

    fold_rows = []
    summary_rows = []

    for target in TARGETS:
        y_raw = y_df[target].to_numpy()
        y, _ = remap_labels(y_raw)

        strat_result = run_stratified(X, y, seed=42)

        # LOBO over the three cooler blocks.
        lobo_fold_scores = []
        for held_out_block in sorted(BLOCK_SLICES):
            train_mask = block_ids != held_out_block
            test_mask = ~train_mask
            fold_result = fit_and_score(X[train_mask], y[train_mask], X[test_mask], y[test_mask], tune=args.tune)
            lobo_fold_scores.append(fold_result["accuracy"])
            fold_rows.append(
                {
                    "target": target,
                    "held_out_block": held_out_block,
                    "accuracy": fold_result["accuracy"],
                    "precision_macro": fold_result["precision_macro"],
                    "recall_macro": fold_result["recall_macro"],
                    "f1_macro": fold_result["f1_macro"],
                    "best_score": fold_result["best_score"],
                    "best_params": json.dumps(fold_result["best_params"], sort_keys=True),
                    "protocol": "lobo",
                    "model": "LightGBM",
                }
            )

        fold_rows.append(
            {
                "target": target,
                "held_out_block": 0,
                "accuracy": strat_result["accuracy"],
                "precision_macro": strat_result["precision_macro"],
                "recall_macro": strat_result["recall_macro"],
                "f1_macro": strat_result["f1_macro"],
                "best_score": np.nan,
                "best_params": json.dumps(LGBM_FIXED_PARAMS, sort_keys=True),
                "protocol": "stratified",
                "model": "LightGBM",
            }
        )

        peec_row = comp_ref[comp_ref["Target"] == TARGET_DISPLAY[target]].iloc[0]
        lobo_target = lobo_name_map[target]
        lobo_row = lobo_json["aggregate"][target]

        lobo_inner_cv_scores = [row["best_score"] for row in fold_rows if row["target"] == target and row["protocol"] == "lobo"]

        summary_rows.append(
            {
                "target": target,
                "target_display": TARGET_DISPLAY[target],
                "lightgbm_strat_accuracy": strat_result["accuracy"],
                "lightgbm_strat_macro_f1": strat_result["f1_macro"],
                "lightgbm_strat_inner_cv_macro_f1": strat_result["best_score"],
                "lightgbm_lobo_mean_accuracy": float(np.mean(lobo_fold_scores)),
                "lightgbm_lobo_std_accuracy": float(np.std(lobo_fold_scores, ddof=1)),
                "lightgbm_lobo_mean_inner_cv_macro_f1": float(np.nanmean(lobo_inner_cv_scores)) if args.tune else np.nan,
                "peecom_strat_accuracy": float(peec_row["PEECOM"]),
                "peecom_best_model": str(peec_row["Best_Model"]),
                "peecom_best_score": float(peec_row["Best_Score"]),
                "peecom_lobo_mean_accuracy": float(lobo_row["lobo_mean"]),
                "peecom_lobo_std_accuracy": float(lobo_row["lobo_std"]),
                "lobo_target_label": lobo_target,
            }
        )

    fold_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)

    fold_df.to_csv(OUT_DIR / "lightgbm_fold_results.csv", index=False)
    summary_df.to_csv(OUT_DIR / "lightgbm_summary_by_target.csv", index=False)

    comparison = summary_df[[
        "target",
        "target_display",
        "peecom_strat_accuracy",
        "lightgbm_strat_accuracy",
        "peecom_lobo_mean_accuracy",
        "lightgbm_lobo_mean_accuracy",
        "peecom_lobo_std_accuracy",
        "lightgbm_lobo_std_accuracy",
    ]].copy()
    comparison["strat_delta_lightgbm_minus_peecom"] = (
        comparison["lightgbm_strat_accuracy"] - comparison["peecom_strat_accuracy"]
    )
    comparison["lobo_delta_lightgbm_minus_peecom"] = (
        comparison["lightgbm_lobo_mean_accuracy"] - comparison["peecom_lobo_mean_accuracy"]
    )
    comparison.to_csv(OUT_DIR / "lightgbm_vs_peecom_comparison.csv", index=False)

    manifest = {
        "model": "LightGBM",
        "library": "lightgbm",
        "library_version": lgb.__version__,
        "parameters": LGBM_FIXED_PARAMS,
        "search_space": LGBM_SEARCH_SPACE,
        "search_protocol": {
            "inner_cv_splits": INNER_CV_SPLITS,
            "search_iterations": SEARCH_ITERATIONS,
            "scoring": "f1_macro",
            "random_state": 42,
        },
        "comparison_mode": "fixed_by_default" if not args.tune else "tuned_sensitivity",
        "tuning_enabled": bool(args.tune),
        "splits": {
            "stratified": "80/20 train/test, random_state=42, stratify by target",
            "lobo": "3-fold block holdout over cooler-condition blocks",
        },
        "feature_input": "processed CMOHS X_full.csv with column names preserved",
        "preprocessing": "none for LightGBM; all tuning restricted to training partitions when enabled",
    }
    (OUT_DIR / "lightgbm_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("LightGBM baseline comparison completed.")
    print(comparison.to_string(index=False))
    print(f"\nSaved results to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())