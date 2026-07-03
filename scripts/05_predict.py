"""Step 5 (optional): run a trained model on new forcings — the LSTM as a tool.

Loads a model saved by scripts/03_train_lstm.py and predicts discharge for a CSV
of forcings (it must have the same feature columns used in training). A prediction
is produced for every day that has a full `seq_len` of history behind it.

    python scripts/03_train_lstm.py                                   # writes results/model.pt
    python scripts/05_predict.py --model results/model.pt --csv data/synthetic/basin.csv
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lstm_hydrology import RunoffLSTM, TRANSFORMS, make_windows
from lstm_hydrology import metrics as M


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", type=Path, default=Path("results/model.pt"))
    ap.add_argument("--csv", type=Path, default=Path("data/synthetic/basin.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/predictions.csv"))
    args = ap.parse_args()

    bundle = torch.load(args.model, weights_only=False)
    features, seq_len = bundle["features"], bundle["seq_len"]
    x_mean = np.asarray(bundle["x_mean"], dtype=np.float32)
    x_std = np.asarray(bundle["x_std"], dtype=np.float32)
    _, inverse = TRANSFORMS[bundle["target_transform"]]

    df = pd.read_csv(args.csv, index_col=0, parse_dates=True)
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise SystemExit(f"CSV is missing required feature columns: {missing}")
    if len(df) < seq_len:
        raise SystemExit(f"need at least seq_len={seq_len} rows, got {len(df)}")

    feats = (df[features].to_numpy(np.float32) - x_mean) / x_std
    X, _ = make_windows(feats, np.zeros(len(feats), np.float32), seq_len)

    model = RunoffLSTM(len(features), bundle["hidden"], bundle["layers"], bundle["dropout"])
    model.load_state_dict(bundle["model_state"])
    model.eval()
    with torch.no_grad():
        pred_std = model(torch.from_numpy(X)).numpy()
    sim = inverse(pred_std * bundle["y_std"] + bundle["y_mean"])

    dates = df.index[seq_len - 1:]  # one prediction per window, tagged by its last day
    out = pd.DataFrame({"date": dates, "discharge_pred": sim}).set_index("date")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out)
    print(f"Wrote {len(out):,} predictions to {args.out}")

    if "discharge" in df.columns:  # if the truth is present, score and plot
        obs = df["discharge"].to_numpy()[seq_len - 1:]
        print("Skill vs observed:", {k: round(v, 3) for k, v in M.summary(obs, sim).items()})
        n = min(730, len(sim))
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(obs[:n], color="black", lw=1.0, label="observed")
        ax.plot(sim[:n], color="#C44E52", lw=1.0, alpha=0.8, label="predicted")
        ax.set_xlabel("day")
        ax.set_ylabel("Discharge [mm/day]")
        ax.set_title("Prediction from saved model")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out.with_suffix(".png"), dpi=120)
        print(f"Saved {args.out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
