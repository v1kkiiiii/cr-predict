"""
Deck-vs-deck win predictor.

Logistic regression is the main model here on purpose, not just for speed:
its coefficients on the card-presence-difference features ARE a real,
data-derived strength rating for every card — literally "how much having
this card in your deck instead of not having it moved your real win
probability," fit directly from ~700K real match outcomes. That's the same
idea as an Elo rating, just estimated all at once via regression instead of
updated game-by-game.

A gradient boosting model (trained on a subsample, since GBMs don't scale
to 700K rows x 108 features the way logistic regression does) is added on
top to catch any non-linear card-interaction effects the linear model
can't see, and the two are averaged.
"""

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler


class DeckPredictor:
    def __init__(self, gbm_subsample: int = 150_000, gbm_n_estimators: int = 150):
        self.logistic = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
        self.gbm = GradientBoostingClassifier(
            n_estimators=gbm_n_estimators, max_depth=4, learning_rate=0.08,
            subsample=0.8, random_state=42
        )
        self.gbm_subsample = gbm_subsample
        self.scaler = StandardScaler()
        self.feature_names = None
        self.weights = {"logistic": 0.6, "gbm": 0.4}

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names = X.columns.tolist()
        X_arr = X.values
        y_arr = y.values

        X_scaled = self.scaler.fit_transform(X_arr)

        print(f"[INFO] Fitting logistic regression on all {len(X):,} real battles...")
        self.logistic.fit(X_scaled, y_arr)

        if len(X) > self.gbm_subsample:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X), self.gbm_subsample, replace=False)
            X_gbm, y_gbm = X_scaled[idx], y_arr[idx]
        else:
            X_gbm, y_gbm = X_scaled, y_arr

        print(f"[INFO] Fitting gradient boosting on a {len(X_gbm):,}-battle subsample...")
        self.gbm.fit(X_gbm, y_gbm)

        return self

    def predict_proba(self, X):
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_names].values
        X_scaled = self.scaler.transform(X)
        p_log = self.logistic.predict_proba(X_scaled)[:, 1]
        p_gbm = self.gbm.predict_proba(X_scaled)[:, 1]
        return self.weights["logistic"] * p_log + self.weights["gbm"] * p_gbm

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def card_ratings(self) -> pd.DataFrame:
        """
        Real, data-derived card strength ratings — the logistic regression's
        coefficients on each card's presence-difference feature, scaled back
        to be comparable. Positive = having this card correlates with
        winning more, in this real dataset.
        """
        card_features = [f for f in self.feature_names if f.startswith("card_")]
        coefs = self.logistic.coef_[0]
        scale = self.scaler.scale_

        rows = []
        for f in card_features:
            idx = self.feature_names.index(f)
            card_name = f[len("card_"):]
            # Coefficient in original (unscaled) feature space
            raw_coef = coefs[idx] / scale[idx]
            rows.append({"card": card_name, "rating": raw_coef})

        return pd.DataFrame(rows).sort_values("rating", ascending=False).reset_index(drop=True)

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "DeckPredictor":
        with open(path, "rb") as f:
            return pickle.load(f)
