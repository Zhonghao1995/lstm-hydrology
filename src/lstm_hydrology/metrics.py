"""Hydrology evaluation metrics on observed/simulated discharge.

Why not just RMSE? In hydrology a model is judged on how well it reproduces the
*shape* of the hydrograph, not just average error. See docs/03_hydrology_metrics.md.
"""
import numpy as np


def nse(obs, sim) -> float:
    """Nash-Sutcliffe Efficiency. 1 = perfect, 0 = no better than the mean, <0 = worse."""
    obs, sim = np.asarray(obs), np.asarray(sim)
    denom = np.sum((obs - obs.mean()) ** 2)
    return float(1.0 - np.sum((sim - obs) ** 2) / denom)


def kge(obs, sim):
    """Kling-Gupta Efficiency, returned with its (r, alpha, beta) components."""
    obs, sim = np.asarray(obs), np.asarray(sim)
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = sim.std() / obs.std()    # variability ratio
    beta = sim.mean() / obs.mean()   # bias ratio
    value = 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return float(value), float(r), float(alpha), float(beta)


def rmse(obs, sim) -> float:
    obs, sim = np.asarray(obs), np.asarray(sim)
    return float(np.sqrt(np.mean((sim - obs) ** 2)))


def pbias(obs, sim) -> float:
    """Percent bias. Positive => the model overestimates on average."""
    obs, sim = np.asarray(obs), np.asarray(sim)
    return float(100.0 * np.sum(sim - obs) / np.sum(obs))


def fhv(obs, sim, h: float = 0.02) -> float:
    """High-flow (top `h`) volume bias, %. Positive = floods overestimated.

    Compares the high tail of the flow-duration curve (each series sorted
    independently), so it is a flood-focused score.
    """
    obs = np.sort(np.asarray(obs))[::-1]
    sim = np.sort(np.asarray(sim))[::-1]
    k = max(1, int(np.ceil(h * len(obs))))
    o, s = obs[:k], sim[:k]
    return float(100.0 * (s.sum() - o.sum()) / o.sum())


def flv(obs, sim, low: float = 0.30) -> float:
    """Low-flow (bottom `low`) volume bias, %. Positive = baseflow overestimated."""
    obs = np.sort(np.asarray(obs))
    sim = np.sort(np.asarray(sim))
    k = max(1, int(np.ceil(low * len(obs))))
    o, s = obs[:k], sim[:k]
    denom = o.sum()
    return float(100.0 * (s.sum() - o.sum()) / denom) if denom > 0 else float("nan")


def timing_lag_days(obs, sim, max_lag: int = 10) -> int:
    """Whole-day lag in [-max_lag, max_lag] where sim best lines up with obs.

    Positive = the simulation is late (its peaks arrive after the observed ones).
    """
    o = np.asarray(obs) - np.mean(obs)
    s = np.asarray(sim) - np.mean(sim)
    best_lag, best_corr = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:  # sim late: compare obs[t] with sim[t + lag]
            a, b = o[: len(o) - lag], s[lag:]
        elif lag < 0:  # sim early
            a, b = o[-lag:], s[: len(s) + lag]
        else:
            a, b = o, s
        if len(a) < 2:
            continue
        corr = float(np.corrcoef(a, b)[0, 1])
        if corr > best_corr:
            best_corr, best_lag = corr, lag
    return best_lag


def summary(obs, sim) -> dict:
    """All metrics at once (incl. flood-focused FHV/FLV), serialisable dict."""
    value, r, _alpha, _beta = kge(obs, sim)
    return {
        "NSE": nse(obs, sim),
        "KGE": value,
        "RMSE": rmse(obs, sim),
        "PBIAS_%": pbias(obs, sim),
        "FHV_%": fhv(obs, sim),
        "FLV_%": flv(obs, sim),
        "lag_days": timing_lag_days(obs, sim),
        "r": r,
    }
