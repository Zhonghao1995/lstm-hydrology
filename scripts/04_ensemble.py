"""Step 4 (optional): train an ensemble of LSTMs and compare to single models.

Different random seeds settle in different minima; averaging their predictions is
a simple, reliable way to gain skill and smooth out the seed-to-seed variance —
standard practice in operational LSTM streamflow forecasting.

    python scripts/04_ensemble.py --n 5
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from lstm_hydrology import RunoffLSTM, TRANSFORMS, build_splits, fit, get_device, predict
from lstm_hydrology import metrics as M


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--csv", type=Path, default=Path("data/synthetic/basin.csv"))
    ap.add_argument("--features", nargs="+", default=["precip", "temp"])
    ap.add_argument("--target-transform", choices=list(TRANSFORMS), default="log")
    ap.add_argument("--n", type=int, default=5, help="ensemble members (one per seed)")
    ap.add_argument("--seq-len", type=int, default=90)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--outdir", type=Path, default=Path("results"))
    args = ap.parse_args()

    forward, inverse = TRANSFORMS[args.target_transform]
    df = pd.read_csv(args.csv, index_col="date", parse_dates=True)
    df["_target"] = forward(df["discharge"].to_numpy())
    datasets, y_scaler, _ = build_splits(
        df, feature_cols=args.features, target_col="_target", seq_len=args.seq_len
    )
    device = get_device(args.device)
    print(f"device: {device}   members: {args.n}")

    member_sims, single_nse, obs = [], [], None
    for seed in range(args.n):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = RunoffLSTM(len(args.features), args.hidden, dropout=args.dropout)
        fit(model, datasets["train"], datasets["val"], epochs=args.epochs,
            lr=args.lr, device=device, verbose=False)
        pred_std, obs_std = predict(model, datasets["test"], device=device)
        sim = inverse(y_scaler.inverse_transform(pred_std))
        if obs is None:
            obs = inverse(y_scaler.inverse_transform(obs_std))
        member_sims.append(sim)
        single_nse.append(M.nse(obs, sim))
        print(f"  member {seed}: NSE={single_nse[-1]:.3f}")

    ensemble = np.mean(member_sims, axis=0)  # average predictions in mm/day
    scores = M.summary(obs, ensemble)
    print(f"\nsingle-model NSE : mean {np.mean(single_nse):.3f}, best {max(single_nse):.3f}")
    print(f"ensemble  NSE    : {scores['NSE']:.3f}   (KGE {scores['KGE']:.3f})")
    gain = scores["NSE"] - np.mean(single_nse)
    print(f"ensemble gain over the average member: {gain:+.3f} NSE")

    args.outdir.mkdir(parents=True, exist_ok=True)
    _plot(obs, member_sims, ensemble, scores, args.n, args.outdir / "05_ensemble_test.png")
    print(f"Saved {args.outdir / '05_ensemble_test.png'}")


def _plot(obs, members, ensemble, scores, n, path):
    days = min(730, len(obs))
    fig, ax = plt.subplots(figsize=(12, 4))
    for sim in members:
        ax.plot(sim[:days], color="#C44E52", lw=0.5, alpha=0.25)
    ax.plot([], [], color="#C44E52", lw=0.8, alpha=0.6, label="members")
    ax.plot(obs[:days], color="black", lw=1.0, label="observed")
    ax.plot(ensemble[:days], color="#1F6FEB", lw=1.2, label=f"ensemble mean (n={n})")
    ax.set_xlabel("days into test period")
    ax.set_ylabel("Discharge [mm/day]")
    ax.set_title(f"Ensemble hydrograph (test)   NSE={scores['NSE']:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
