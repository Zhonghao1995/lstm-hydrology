"""Fast unit + smoke tests for the lstm_hydrology package (run by CI on CPU)."""
import numpy as np
import torch

import lstm_hydrology as L
from lstm_hydrology import metrics as M


# --- metrics ---------------------------------------------------------------

def test_metrics_perfect():
    x = np.random.default_rng(0).gamma(1.0, 2.0, 500)
    assert M.nse(x, x) == 1.0
    assert M.rmse(x, x) == 0.0
    assert abs(M.pbias(x, x)) < 1e-9
    assert abs(M.fhv(x, x)) < 1e-9
    kge, r, alpha, beta = M.kge(x, x)
    assert abs(kge - 1.0) < 1e-9


def test_flood_metric_signs():
    obs = np.array([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 100])
    under = obs.copy()
    under[-1] = 80  # under-predict the flood peak
    assert M.fhv(obs, under) < 0
    over = obs.copy()
    over[0] = 5  # over-predict a low flow
    assert M.flv(obs, over) > 0


def test_timing_lag_positive_when_sim_is_late():
    base = np.sin(np.linspace(0, 20 * np.pi, 400))
    obs, sim = base[3:], base[:-3]  # sim peaks 3 samples after obs -> late
    assert M.timing_lag_days(obs, sim, max_lag=10) == 3


# --- transforms ------------------------------------------------------------

def test_transforms_roundtrip():
    x = np.array([0.0, 0.5, 3.0, 42.0])
    for name, (fwd, inv) in L.TRANSFORMS.items():
        assert np.allclose(inv(fwd(x)), x, atol=1e-5), name


# --- data ------------------------------------------------------------------

def test_make_dataset():
    df = L.make_dataset(n_years=3, seed=1)
    assert list(df.columns) == ["precip", "temp", "discharge"]
    assert len(df) == 3 * 365
    assert (df["discharge"] >= 0).all()
    assert (df["precip"] >= 0).all()


def test_make_windows_alignment():
    feats = np.arange(20, dtype=np.float32).reshape(10, 2)
    target = np.arange(10, dtype=np.float32)
    X, y = L.make_windows(feats, target, seq_len=3)
    assert X.shape == (8, 3, 2)
    assert y.shape == (8,)
    assert y[0] == 2.0  # label is the last day of the window
    assert np.array_equal(X[0], feats[0:3])


def test_build_splits_returns_scalers():
    df = L.make_dataset(n_years=5, seed=0)
    datasets, y_scaler, x_scaler = L.build_splits(
        df, ["precip", "temp"], "discharge", seq_len=20
    )
    assert set(datasets) == {"train", "val", "test"}
    assert all(len(datasets[k]) > 0 for k in datasets)
    xb, yb = datasets["train"][0]
    assert tuple(xb.shape) == (20, 2)
    assert np.allclose(y_scaler.inverse_transform(y_scaler.transform(5.0)), 5.0)
    assert len(x_scaler.mean) == 2


# --- model -----------------------------------------------------------------

def test_model_forward_shape():
    model = L.RunoffLSTM(n_features=2, hidden_size=8)
    out = model(torch.zeros(4, 15, 2))
    assert out.shape == (4,)


def test_state_dict_roundtrip():
    """What scripts/05_predict.py relies on: reload gives identical output."""
    torch.manual_seed(0)
    m1 = L.RunoffLSTM(2, 8).eval()
    x = torch.randn(3, 12, 2)
    with torch.no_grad():
        a = m1(x)
    m2 = L.RunoffLSTM(2, 8)
    m2.load_state_dict(m1.state_dict())
    m2.eval()
    with torch.no_grad():
        b = m2(x)
    assert torch.allclose(a, b)


# --- end to end ------------------------------------------------------------

def test_train_predict_smoke():
    df = L.make_dataset(n_years=4, seed=0)
    df["_t"] = np.log1p(df["discharge"].to_numpy())
    datasets, y_scaler, _ = L.build_splits(df, ["precip", "temp"], "_t", seq_len=20)
    model = L.RunoffLSTM(2, hidden_size=16)
    history = L.fit(
        model, datasets["train"], datasets["val"],
        epochs=3, batch_size=128, lr=1e-2, device=torch.device("cpu"), verbose=False,
    )
    assert len(history["val_loss"]) == 3
    assert np.isfinite(history["val_loss"][-1])
    pred, obs = L.predict(model, datasets["test"], device=torch.device("cpu"))
    assert pred.shape == obs.shape
    assert np.isfinite(M.nse(obs, pred))
