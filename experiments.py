"""D3QN training experiments, scored on VALIDATION only (the test set is never touched).

Usage:
    python experiments.py baseline windows_250
    python experiments.py --list

Each run appends one row to results/experiments.csv and saves its training curves to
results/experiments/<name>_seed<seed>.csv.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from modules.preprocessing import preprocessing
from modules.feature_engineering import feature_engineering
from modules import dqn
from modules.dqn import EPOCH_STEPS, make_config, prepare_features, select_checkpoint, train_one_seed

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Historical_Data.csv"
RESULTS_DIR = ROOT / "results"

# Shared settings for every experiment: 2 seeds and a 60-epoch budget keep each run short
EXPERIMENT_BASE = make_config(seeds=[42, 7], total_steps=60 * EPOCH_STEPS)

# Each entry overrides EXPERIMENT_BASE. Change one thing at a time.
EXPERIMENTS = {
    "baseline": {},
    "windows_250": {"episode_len": 250},
    "windows_500": {"episode_len": 500},
    "regularised": {"episode_len": 250, "weight_decay": 1e-4, "hidden_dim": 32, "state_noise": 0.1},
    "reg_no_noise": {"episode_len": 250, "weight_decay": 1e-4, "hidden_dim": 32},
    "gamma_0.9": {"episode_len": 250, "weight_decay": 1e-4, "hidden_dim": 32, "state_noise": 0.1,
                  "gamma": 0.9},
    "gamma_0.95": {"episode_len": 250, "weight_decay": 1e-4, "hidden_dim": 32, "state_noise": 0.1,
                   "gamma": 0.95},
    "cosine_lr": {"episode_len": 250, "weight_decay": 1e-4, "hidden_dim": 32, "state_noise": 0.1,
                  "lr_schedule": "cosine"},
}


def summarise(name: str, config: dict, results: list[dict], minutes: float) -> dict:
    """One row: validation quality, train/val gap and stability, for both selection rules."""
    row = {"experiment": name, "seeds": len(results), "minutes": round(minutes, 1)}
    for window in (1, 5):
        val, train = [], []
        for r in results:
            idx = select_checkpoint(r["curve"]["val_sharpe"].tolist(), window)
            val.append(r["curve"]["val_sharpe"].iloc[idx])
            train.append(r["curve"]["train_sharpe"].iloc[idx])
        row[f"val_sharpe_w{window}"] = round(float(np.mean(val)), 3)
        row[f"train_sharpe_w{window}"] = round(float(np.mean(train)), 3)
        row[f"gap_w{window}"] = round(float(np.mean(train) - np.mean(val)), 3)

    # Stability: mean and std of validation Sharpe over the second half of training
    late = pd.concat([r["curve"].iloc[len(r["curve"]) // 2:] for r in results])
    row["val_sharpe_late_mean"] = round(float(late["val_sharpe"].mean()), 3)
    row["val_sharpe_late_std"] = round(float(late["val_sharpe"].std()), 3)
    row["train_sharpe_late_mean"] = round(float(late["train_sharpe"].mean()), 3)
    row["overrides"] = str(EXPERIMENTS[name])
    return row


def run(name: str, data) -> dict:
    config = make_config(EXPERIMENT_BASE, **EXPERIMENTS[name])
    inner_train_df, val_df, _, mean, std = data
    print(f"\n##### Experiment: {name} | {EXPERIMENTS[name]}")

    start = time.time()
    results = [train_one_seed(seed, config, inner_train_df, val_df, mean, std)
               for seed in config["seeds"]]
    minutes = (time.time() - start) / 60

    curves_dir = RESULTS_DIR / "experiments"
    curves_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        r["curve"].to_csv(curves_dir / f"{name}_seed{r['seed']}.csv", index=False)

    row = summarise(name, config, results, minutes)
    log = RESULTS_DIR / "experiments.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
    print(pd.Series(row).to_string())
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("names", nargs="*", help="experiments to run")
    parser.add_argument("--list", action="store_true", help="list available experiments")
    args = parser.parse_args()

    if args.list or not args.names:
        for name, overrides in EXPERIMENTS.items():
            print(f"{name:<14} {overrides}")
        return
    unknown = [n for n in args.names if n not in EXPERIMENTS]
    if unknown:
        parser.error(f"unknown experiments: {unknown}")

    df = preprocessing(DATA_PATH)
    _, _, train_prices, test_prices = feature_engineering(df)
    data = prepare_features(train_prices, test_prices)   # the test frame is ignored here

    for name in args.names:
        run(name, data)


if __name__ == "__main__":
    main()
