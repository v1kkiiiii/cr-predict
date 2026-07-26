# cr-predict

Predicts who wins a Clash Royale 1v1 based on both players' decks, trained on real ladder battles. Wanted a fun follow-up to my NBA prediction project, so I did the same thing but for Clash Royale: real match data, honest validation, no made-up numbers.

## What it does

Give it two 8-card decks and it'll tell you player 1's win probability. Under the hood it's mostly a logistic regression over "which cards does deck 1 have that deck 2 doesn't," which sounds simple but is actually kind of neat. The model's coefficients end up being a real, data-derived strength rating for every single card, estimated straight from about 700K real battles. Basically an Elo rating for cards, except instead of updating game by game like the NBA project did, it's fit all at once with regression. A gradient boosted model trained on top catches whatever nonlinear stuff the linear model misses.

## The data

About 719,000 real ranked ladder battles from December 2021. Both players' full decks, both trophy counts, and who actually won. Comes from [nonrice/clash-royale-battle-predictor](https://github.com/nonrice/clash-royale-battle-predictor) (MIT licensed), originally scraped through the official Clash Royale API. I dropped about 2,900 exact duplicate rows so the same battle couldn't end up in both my train and test sets.

Elixir costs for each card are also real, pulled from [RoyaleAPI's static card data](https://github.com/RoyaleAPI/cr-api-data), not guessed.

One thing worth flagging: this dataset only has card identity, not card level. In real Clash Royale a level 13 Hog Rider beats a level 9 Hog Rider pretty much every time regardless of skill, and none of that is captured here, just whether the card was in the deck or not. That's a real limitation, not something I'm hiding.

### About data recency

The battle data here is from December 2021, real but old. The Clash Royale meta has changed a lot since then (new cards, multiple rebalances). I looked for something more current: there's a real, much bigger dataset (Season 18, around December 2024, 37.9M matches, and it even has card levels), but it's Kaggle hosted and needs a free Kaggle account plus API token to download. No way around that. `fetch_recent_data.py` handles the download if you want to set that up (it's about a 2 minute signup). I haven't personally verified its exact column layout since I can't download it myself without those credentials, so `data_pipeline.py` isn't wired up to it yet. That's a quick follow up once someone (me or you) actually looks at the real headers.

Worth noting, a couple of public projects using that same Season 18 dataset report suspiciously perfect results (97%+ accuracy, 0.999 AUC) from including card level features. That's very likely leakage, since card level is basically a proxy for account progression, which is close to circular with who wins. If you extend this with that dataset, a real, honest result on deck vs deck prediction should look more like this project's numbers than that.

## Results

Split is a stratified random 80/20, not chronological, since this is a single month snapshot with no timestamps to split on. There's no "future" to leak from here, unlike the NBA project where a random split would've been cheating.

- AUC-ROC: 0.575
- Accuracy: 56.6%
- Naive baseline (just picking whoever has more trophies) gets 53.7%, so the model's real edge is about +2.9 percentage points over that.

Not going to dress this up. Deck identity alone doesn't explain a ton of variance in high ladder Clash Royale. The format is deliberately balanced, and a lot of what determines a match (player skill, card levels, actual play) isn't in this dataset at all. A modest, honest lift over baseline is a more believable result than a big flashy number would be.

Calibration is solid though. When the model says about 76% win probability, real battles in that bucket were won about 77% of the time.

## The card ratings are the fun part

Since the model is mostly logistic regression on card presence, you get a real leaderboard of which cards actually correlated with winning in real December 2021 ladder play. Top of the list: Lava Hound, Cannon Cart, X-Bow, Goblin Giant. Bottom of the list: Mirror, Wizard, Clone, Electro Giant. Full list saves to `data/results/card_ratings.csv` after training.

## Running it

```bash
pip install -r requirements.txt

# downloads real data (about 47mb, one time) and trains on it
python train_model.py

# predict a real matchup
python predict.py
```

`predict.py` asks for two decks (8 real card names each, comma separated) and optional trophy counts, then gives you a win probability plus each deck's average elixir and average card rating.

## Stack

Python, pandas, numpy, scikit-learn (logistic regression plus gradient boosting, weighted average).
