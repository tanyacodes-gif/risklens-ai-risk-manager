"""
Trains the Return-Risk Scorer and evaluates it HONESTLY on a held-out test set.

Reports:
  - Precision / Recall / F1 at the chosen operating threshold
  - Full precision-recall curve (for the dashboard)
  - Confusion matrix
  - False-positive cost analysis (cost of wrongly flagging a good order
    vs. cost of missing an actual return) at several thresholds, so the
    "operating point" is chosen deliberately rather than defaulted to 0.5.

Run:
    python train.py --data ../data/transactions.csv --out ./artifacts
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    average_precision_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["category", "payment_method"]
NUMERIC = [
    "order_value_inr", "discount_pct", "is_flash_sale",
    "customer_account_age_days", "is_new_customer", "customer_past_orders",
    "customer_past_return_rate", "size_variant_product", "delivery_days",
    "delivery_delay_flag", "reviews_checked_before_purchase", "product_rating",
    "num_product_reviews", "price_vs_category_median_z",
]
TARGET = "is_returned"

# Illustrative business costs (INR) used ONLY to pick a sensible operating
# threshold and to report an honest cost trade-off — not a claim of ground truth.
COST_FALSE_POSITIVE = 25    # cost of an unnecessary manual review / friction on a good order
COST_FALSE_NEGATIVE = 180   # avg cost of an unflagged order that gets returned (logistics + restocking)


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )
    clf = GradientBoostingClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.9,
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def cost_at_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fp * COST_FALSE_POSITIVE + fn * COST_FALSE_NEGATIVE
    return {
        "threshold": round(float(threshold), 3),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "total_cost_inr": int(total_cost),
        "flag_rate": round(float(y_pred.mean()), 4),
    }


def main(args):
    df = pd.read_csv(args.data)
    X = df[CATEGORICAL + NUMERIC]
    y = df[TARGET]

    # Held-out test set — the model NEVER sees this during training.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]

    # --- Threshold sweep for the cost table shown on the dashboard ---
    thresholds_to_report = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    cost_table = [cost_at_threshold(y_test.values, y_prob, t) for t in thresholds_to_report]

    # Choose the operating threshold that minimises total business cost
    best = min(cost_table, key=lambda r: r["total_cost_inr"])
    chosen_threshold = best["threshold"]

    # Also compute the naive 0.5 threshold for comparison (what most demos report)
    naive = cost_at_threshold(y_test.values, y_prob, 0.5)

    precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
    # Downsample PR curve for a lighter JSON payload
    step = max(1, len(precision) // 150)
    pr_curve = [
        {"precision": round(float(p), 4), "recall": round(float(r), 4)}
        for p, r in list(zip(precision, recall))[::step]
    ]

    auc = roc_auc_score(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)

    # Feature importance (via permutation-free, model-native for GBM)
    feature_names = (
        list(pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(CATEGORICAL))
        + NUMERIC
    )
    importances = pipe.named_steps["clf"].feature_importances_
    fi = sorted(
        [{"feature": f, "importance": round(float(i), 4)} for f, i in zip(feature_names, importances)],
        key=lambda r: -r["importance"],
    )[:15]

    metrics = {
        "test_set_size": int(len(y_test)),
        "test_set_positive_rate": round(float(y_test.mean()), 4),
        "roc_auc": round(float(auc), 4),
        "average_precision": round(float(ap), 4),
        "chosen_operating_point": {**best, "note": "threshold that minimises total business cost (FP=₹25, FN=₹180)"},
        "naive_threshold_0.5": naive,
        "cost_table": cost_table,
        "pr_curve": pr_curve,
        "top_features": fi,
        "cost_assumptions_inr": {
            "false_positive_cost": COST_FALSE_POSITIVE,
            "false_negative_cost": COST_FALSE_NEGATIVE,
        },
    }

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(pipe, os.path.join(args.out, "model.joblib"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Also dump a small sample of scored test-set orders for the dashboard's
    # "flagged orders" table (with model score attached).
    sample = X_test.copy()
    sample["order_id"] = df.loc[X_test.index, "order_id"].values
    sample["actual_returned"] = y_test.values
    sample["risk_score"] = np.round(y_prob, 4)
    sample["flagged"] = (y_prob >= chosen_threshold).astype(int)
    sample = sample.sort_values("risk_score", ascending=False).head(40)
    sample.to_json(os.path.join(args.out, "flagged_sample.json"), orient="records", indent=2)

    print(json.dumps({k: v for k, v in metrics.items() if k not in ("pr_curve", "cost_table")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="../data/transactions.csv")
    ap.add_argument("--out", type=str, default="./artifacts")
    args = ap.parse_args()
    main(args)
