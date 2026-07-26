"""
Clash Royale Deck Predictor — built on ~700K real ladder battles.

Give it two real 8-card decks (and optionally trophy counts) and it'll
give you a win probability for player 1, plus each deck's average
real-data card rating for context.

Usage:
  python predict.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np

from src.models import DeckPredictor
from card_reference import CARD_ELIXIR

MODEL_PATH = Path(__file__).parent / "models" / "deck_predictor.pkl"
CARDLIST_PATH = Path(__file__).parent / "data" / "raw" / "cardlist.csv"

# Common shorthand/nicknames players actually type, mapped to the real card
# name as it appears in the dataset. Not exhaustive — if something's missing,
# predict_matchup() will tell you exactly which name it didn't recognize.
CARD_ALIASES = {
    "log": "The Log",
    "pekka": "P.E.K.K.A",
    "mini pekka": "Mini P.E.K.K.A",
    "super mini pekka": "Super Mini P.E.K.K.A",
    "xbow": "X-Bow",
    "x bow": "X-Bow",
    "3m": "Three Musketeers",
    "eq": "Earthquake",
    "gy": "Graveyard",
    "barb barrel": "Barbarian Barrel",
    "mm": "Mega Minion",
    "skarmy": "Skeleton Army",
    "gobs": "Goblins",
    "spear gobs": "Spear Goblins",
    "ram rider": "Ram Rider",
    "egiant": "Electro Giant",
    "e-giant": "Electro Giant",
    "electro giant": "Electro Giant",
    "giant snowball": "Giant Snowball",
    "snowball": "Giant Snowball",
    "royal giant": "Royal Giant",
    "rg": "Royal Giant",
}

_model_cache = None
_card_names_cache = None


def load_model() -> DeckPredictor:
    global _model_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("No trained model found. Run `python train_model.py` first.")
        _model_cache = DeckPredictor.load(str(MODEL_PATH))
    return _model_cache


def get_real_card_names() -> list:
    global _card_names_cache
    if _card_names_cache is None:
        df = pd.read_csv(CARDLIST_PATH)
        _card_names_cache = sorted(df["card"].tolist())
    return _card_names_cache


def normalize_deck(deck: list, label: str) -> list:
    """
    Clean up a raw deck list: strip whitespace, drop empty tokens (trailing
    commas etc.), resolve common nicknames, and validate against real card
    names — with clear, specific errors instead of just a wrong count.
    """
    valid_names = get_real_card_names()
    valid_lower = {n.lower(): n for n in valid_names}

    # Strip and drop blanks (handles trailing/double commas from copy-paste)
    cleaned = [c.strip() for c in deck if c.strip()]

    if len(cleaned) != 8:
        raise ValueError(
            f"{label} deck needs exactly 8 cards, got {len(cleaned)}: {cleaned}\n"
            f"  (Real Clash Royale decks can't repeat a card or have blanks — "
            f"check for a stray comma or duplicate entry above.)"
        )

    resolved = []
    for c in cleaned:
        key = c.lower()
        if key in CARD_ALIASES:
            resolved.append(CARD_ALIASES[key])
        elif key in valid_lower:
            resolved.append(valid_lower[key])
        else:
            raise ValueError(
                f"'{c}' isn't a real card name in this dataset (and isn't a "
                f"known nickname). Try the exact name, e.g. 'The Log' not "
                f"'Log', 'P.E.K.K.A' not 'Pekka'. Full list: {valid_names}"
            )

    dupes = [c for c in set(resolved) if resolved.count(c) > 1]
    if dupes:
        raise ValueError(
            f"{label} deck has a repeated card ({', '.join(dupes)}) — real "
            f"decks can't have duplicates. Parsed: {resolved}"
        )

    return resolved


def predict_matchup(
    p1_deck: list,
    p2_deck: list,
    p1_trophies: int = 5000,
    p2_trophies: int = 5000,
) -> dict:
    """
    p1_deck / p2_deck: list of 8 real card names (must match names in
    data/raw/cardlist.csv exactly, case-insensitive).
    """
    model = load_model()

    p1_deck = normalize_deck(p1_deck, "P1")
    p2_deck = normalize_deck(p2_deck, "P2")

    card_features = [f for f in model.feature_names if f.startswith("card_")]
    card_names_in_order = [f[len("card_"):] for f in card_features]

    row = {f"card_{c}": 0 for c in card_names_in_order}
    for c in p1_deck:
        row[f"card_{c}"] += 1
    for c in p2_deck:
        row[f"card_{c}"] -= 1

    p1_elixir = np.mean([CARD_ELIXIR.get(c, np.nan) for c in p1_deck])
    p2_elixir = np.mean([CARD_ELIXIR.get(c, np.nan) for c in p2_deck])

    row["trophy_diff"] = p1_trophies - p2_trophies
    row["elixir_diff"] = p1_elixir - p2_elixir

    X = pd.DataFrame([row])[model.feature_names]
    p1_win_prob = float(model.predict_proba(X)[0])

    ratings = model.card_ratings().set_index("card")["rating"]
    p1_avg_rating = np.mean([ratings.get(c, 0) for c in p1_deck])
    p2_avg_rating = np.mean([ratings.get(c, 0) for c in p2_deck])

    return {
        "p1_deck": p1_deck,
        "p2_deck": p2_deck,
        "p1_avg_elixir": round(float(p1_elixir), 2),
        "p2_avg_elixir": round(float(p2_elixir), 2),
        "p1_avg_card_rating": round(float(p1_avg_rating), 4),
        "p2_avg_card_rating": round(float(p2_avg_rating), 4),
        "p1_win_probability": round(p1_win_prob, 4),
        "p2_win_probability": round(1 - p1_win_prob, 4),
    }


def run_cli():
    print("\n" + "="*70)
    print("CLASH ROYALE DECK PREDICTOR — trained on real ladder battles")
    print("="*70)

    load_model()
    names = get_real_card_names()
    print(f"\n{len(names)} real cards available. Type exactly as listed (case-insensitive).")
    print("Examples:", ", ".join(names[:8]), "...\n")

    def ask_deck(label):
        raw = input(f"{label} deck — 8 cards, comma-separated: ").strip()
        return [c.strip() for c in raw.split(",")]

    p1_deck = ask_deck("Player 1")
    p2_deck = ask_deck("Player 2")

    p1_trophies = int(input("Player 1 trophies [5000]: ").strip() or "5000")
    p2_trophies = int(input("Player 2 trophies [5000]: ").strip() or "5000")

    try:
        p1_deck_clean = normalize_deck(p1_deck, "P1")
        p2_deck_clean = normalize_deck(p2_deck, "P2")
    except ValueError as e:
        print(f"\n[ERROR] {e}")
        return

    print(f"\nParsed P1: {', '.join(p1_deck_clean)}")
    print(f"Parsed P2: {', '.join(p2_deck_clean)}")

    result = predict_matchup(p1_deck_clean, p2_deck_clean, p1_trophies, p2_trophies)

    print("\n" + "="*70)
    print("RESULT")
    print("="*70)
    print(f"  P1 deck: {', '.join(result['p1_deck'])}")
    print(f"  P2 deck: {', '.join(result['p2_deck'])}")
    print(f"\n  P1 avg elixir: {result['p1_avg_elixir']}  |  card rating: {result['p1_avg_card_rating']:+.4f}")
    print(f"  P2 avg elixir: {result['p2_avg_elixir']}  |  card rating: {result['p2_avg_card_rating']:+.4f}")
    print(f"\n  P1 win probability: {result['p1_win_probability']*100:.1f}%")
    print(f"  P2 win probability: {result['p2_win_probability']*100:.1f}%")
    print()


if __name__ == "__main__":
    run_cli()
