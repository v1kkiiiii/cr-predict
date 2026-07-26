"""
Clash Royale deck-vs-deck data pipeline — REAL DATA.

Source: nonrice/clash-royale-battle-predictor (MIT licensed), a real scrape
of ~719K ranked ladder battles from December 2021, originally collected via
the official Clash Royale API. Each row is one real battle: both players'
full 8-card decks, both trophy counts, and the real outcome.

This builds two feature groups from that real data:
  - Card presence difference: for each of the 106 real cards, whether it's
    in player 1's deck minus whether it's in player 2's deck (a "bag of
    cards" difference vector). This is what lets a logistic regression
    learn a real per-card strength rating directly as its coefficients —
    same idea as an Elo rating, just fit from real match outcomes instead
    of updated game-by-game.
  - Trophy differential and average deck elixir differential (elixir costs
    are real static game data — see card_reference.py).

No timestamps exist in this dataset (it's a single-month ladder snapshot),
so unlike a multi-season sports dataset there's no meaningful "future" to
leak from — a stratified random split is the right, honest choice here,
not a workaround. Exact duplicate rows are dropped first so the same
battle can't land in both train and test.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import urllib.request
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from card_reference import CARD_ELIXIR

BATTLES_URL = (
    "https://raw.githubusercontent.com/nonrice/clash-royale-battle-predictor/"
    "main/data/data_ord.csv"
)
CARDLIST_URL = (
    "https://raw.githubusercontent.com/nonrice/clash-royale-battle-predictor/"
    "main/data/cardlist.csv"
)


class ClashRoyaleDataPipeline:
    """Fetches and processes real Clash Royale ladder battle data."""

    def __init__(self, cache_dir: str = None):
        self.cache_dir = Path(cache_dir) if cache_dir else Path(__file__).parent.parent / "data"
        self.raw_dir = self.cache_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.battles_path = self.raw_dir / "battles_dec2021.csv"
        self.cardlist_path = self.raw_dir / "cardlist.csv"

    def download(self, force: bool = False):
        if not self.battles_path.exists() or force:
            print("[INFO] Downloading real Clash Royale battle data (~47MB, one-time)...")
            urllib.request.urlretrieve(BATTLES_URL, self.battles_path)
            print(f"[INFO] Downloaded {self.battles_path.stat().st_size / 1e6:.1f} MB")
        else:
            print(f"[INFO] Using cached battle data: {self.battles_path}")

        if not self.cardlist_path.exists() or force:
            urllib.request.urlretrieve(CARDLIST_URL, self.cardlist_path)

    def load_cardlist(self) -> dict:
        """Real card-id -> card-name mapping, as used in the battle dataset."""
        df = pd.read_csv(self.cardlist_path)
        return dict(zip(df["id"], df["card"]))

    def build_features(self, df: pd.DataFrame, id_to_name: dict) -> pd.DataFrame:
        """
        Build the card-presence-difference matrix + trophy/elixir features
        from real battle rows. Vectorized (no python-level row loops) since
        this runs over ~700K real rows.
        """
        p1_cols = [f"p1card{i}" for i in range(1, 9)]
        p2_cols = [f"p2card{i}" for i in range(1, 9)]

        all_ids = sorted(id_to_name.keys())
        n_cards = len(all_ids)
        id_to_idx = {cid: i for i, cid in enumerate(all_ids)}

        n = len(df)
        p1_matrix = np.zeros((n, n_cards), dtype=np.int8)
        p2_matrix = np.zeros((n, n_cards), dtype=np.int8)

        p1_vals = df[p1_cols].values
        p2_vals = df[p2_cols].values

        for slot in range(8):
            p1_idx = np.vectorize(id_to_idx.get)(p1_vals[:, slot])
            p2_idx = np.vectorize(id_to_idx.get)(p2_vals[:, slot])
            p1_matrix[np.arange(n), p1_idx] = 1
            p2_matrix[np.arange(n), p2_idx] = 1

        card_diff = (p1_matrix - p2_matrix).astype(np.float32)
        card_names = [id_to_name[cid] for cid in all_ids]

        # Real elixir cost lookup (from card_reference.py), matched by real card name
        elixir_by_idx = np.array([CARD_ELIXIR.get(name, np.nan) for name in card_names])
        p1_elixir = np.nansum(p1_matrix * elixir_by_idx, axis=1) / 8
        p2_elixir = np.nansum(p2_matrix * elixir_by_idx, axis=1) / 8

        feat = pd.DataFrame(card_diff, columns=[f"card_{n}" for n in card_names])
        feat["trophy_diff"] = df["p1trophies"].values - df["p2trophies"].values
        feat["elixir_diff"] = p1_elixir - p2_elixir
        feat["p1_win"] = df["outcome"].values

        return feat, card_names

    def process(self, dedupe: bool = True) -> tuple:
        """
        Full pipeline: download real data -> dedupe -> build real features.
        Returns (feature_df, card_names_list).
        """
        self.download()

        df = pd.read_csv(self.battles_path)
        if "Unnamed: 0" in df.columns:
            df = df.drop(columns=["Unnamed: 0"])

        before = len(df)
        if dedupe:
            df = df.drop_duplicates().reset_index(drop=True)
        print(f"[INFO] {len(df)} real battles ({before - len(df)} exact duplicates dropped)")

        id_to_name = self.load_cardlist()
        feat, card_names = self.build_features(df, id_to_name)

        print(f"[INFO] Built features for {len(feat)} real battles, {len(card_names)} real cards")
        return feat, card_names


if __name__ == "__main__":
    pipeline = ClashRoyaleDataPipeline()
    feat, card_names = pipeline.process()

    print(f"\nFeature matrix shape: {feat.shape}")
    print(f"P1 win rate (real): {feat['p1_win'].mean()*100:.1f}%")
    print(f"\nSample columns: {feat.columns[:5].tolist()} ... trophy_diff, elixir_diff, p1_win")
