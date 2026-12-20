# Square One — Task 1: Chess Player Rating (Elo) Prediction

- **Name:** [Aarav Agarwal]
- **Roll Number:** [260101003]

## Overview
This repository contains my solution for **Task 1 (Chess Player Rating Prediction)** of the IITG.ai Square One recruitment challenge.

## Approach & Progression
- **Data Cleaning:** Cleaned Elo strings (`?`), normalized `result` and `time_control` formats, reconstructed missing game results using checkmate (`#`) parity, recalculated `num_moves` from `moves_uci`, removed Elo outliers (`<=100` or `>=3000`), and deduplicated by `game_id`.
- **Feature Engineering:** Extracted move/piece counts, checks, captures, castling, promotions, end/stage material balances (opening, middlegame, endgame), blunder counts and value lost, rate features, individual first 10 moves, and combined opening sequences.
- **Model Architecture:** Stacked **CatBoostRegressor** (MAE loss) with 5-fold out-of-fold **Ridge** predictions trained on TF-IDF n-grams (`(1, 4)`) of `moves_uci` + `moves_san`.
- **Validation Progression (Avg MAE):**
  - RandomForest (basic counts): `216.34`
  - RandomForest (+ material balance): `213.08`
  - CatBoost (+ game stage material): `201.00`
  - CatBoost (+ openings, `time_control`, `result`): `172.84`
  - CatBoost (+ blunders, combined openings, rate features): `171.49`
  - Ridge alone: `170.75`
  - CatBoost + Ridge Blend (50/50): `164.73`
  - **Stacked CatBoost (+ Ridge OOF features): `157.77`**
