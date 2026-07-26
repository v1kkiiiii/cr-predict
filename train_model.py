"""
Train the deck-vs-deck predictor on real Clash Royale ladder battles and
validate honestly.

Run: python train_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss, brier_score_loss

from src.data_pipeline import ClashRoyaleDataPipeline
from src.models import DeckPredictor

MODEL_PATH = Path(__file__).parent / "models" / "deck_predictor.pkl"


def main():
    print("\n" + "="*70)
    print("TRAINING ON REAL CLASH ROYALE LADDER BATTLES (Dec 2021)")
    print("="*70)

    # ---- 1. Load real data ----
    pipeline = ClashRoyaleDataPipeline()
    feat, card_names = pipeline.process()

    y = feat["p1_win"]
    X = feat.drop(columns=["p1_win"])

    print(f"\n[DATA] {len(feat):,} real battles, {len(card_names)} real cards")
    print(f"[DATA] Real P1 win rate: {y.mean()*100:.1f}%")

    # ---- 2. Split ----
    # No timestamps in this dataset (single-month ladder snapshot), so a
    # stratified random split is the honest choice, not a workaround.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Train: {len(X_train):,} | Test: {len(X_test):,} (stratified random, exact dupes already dropped)")

    # ---- 3. Train ----
    model = DeckPredictor()
    model.fit(X_train, y_train)

    # ---- 4. Honest evaluation ----
    print(f"\n[EVAL] Scoring on {len(X_test):,} real held-out battles...")

    test_probs = model.predict_proba(X_test)
    test_preds = model.predict(X_test)

    auc = roc_auc_score(y_test, test_probs)
    acc = accuracy_score(y_test, test_preds)
    ll = log_loss(y_test, test_probs)
    brier = brier_score_loss(y_test, test_probs)

    # Naive baseline: whoever has more trophies wins
    naive_pred = (X_test["trophy_diff"] > 0).astype(int)
    naive_acc = accuracy_score(y_test, naive_pred)

    print(f"\n{'='*70}")
    print("REAL RESULTS (held-out battles)")
    print(f"{'='*70}")
    print(f"  AUC-ROC:              {auc:.4f}")
    print(f"  Accuracy:             {acc:.4f}")
    print(f"  Log loss:             {ll:.4f}")
    print(f"  Brier score:          {brier:.4f}  (lower is better; 0.25 = coin flip)")
    print(f"  Naive baseline acc:   {naive_acc:.4f}  (always predict higher-trophy player wins)")
    print(f"  Model lift over naive baseline: {(acc - naive_acc)*100:+.1f} percentage points")

    # ---- 5. Calibration ----
    print(f"\n[CALIBRATION] Predicted probability buckets vs real outcomes:")
    calib_df = pd.DataFrame({"pred": test_probs, "actual": y_test.values})
    calib_df["bucket"] = pd.cut(calib_df["pred"], bins=[0, 0.4, 0.5, 0.6, 0.7, 1.0])
    calib = calib_df.groupby("bucket", observed=True).agg(
        n=("actual", "count"), predicted_avg=("pred", "mean"), actual_rate=("actual", "mean")
    )
    print(calib.to_string())

    # ---- 6. Card ratings — the fun part ----
    print(f"\n[CARD RATINGS] Real, data-derived card strength (from ~700K real battles):")
    ratings = model.card_ratings()

    print(f"\n  Top 10 strongest cards (highest real win-rate contribution):")
    for _, row in ratings.head(10).iterrows():
        print(f"    {row['card']:22s} {row['rating']:+.4f}")

    print(f"\n  Bottom 10 weakest cards:")
    for _, row in ratings.tail(10).iterrows():
        print(f"    {row['card']:22s} {row['rating']:+.4f}")

    # ---- 7. Save ----
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save(str(MODEL_PATH))

    out_path = Path(__file__).parent / "data" / "results"
    out_path.mkdir(parents=True, exist_ok=True)
    ratings.to_csv(out_path / "card_ratings.csv", index=False)

    print(f"\n[SAVED] Model: {MODEL_PATH}")
    print(f"[SAVED] Full card ratings: {out_path / 'card_ratings.csv'}")

    print(f"\n{'='*70}")
    print("DONE — every number above came from real battles, real decks, real outcomes.")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
