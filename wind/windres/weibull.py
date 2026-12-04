"""Two-parameter Weibull fitting and goodness-of-fit diagnostics.

Method: maximum likelihood (location fixed at 0) on strictly positive speeds above a calm
threshold. Calms (V <= calm_threshold) are excluded from the fit and reported as calm_fraction,
so the fitted distribution describes non-calm hours only.

MLE equation for k (Cohen 1965):
    sum(v^k ln v)/sum(v^k) - 1/k - mean(ln v) = 0,     A = (mean(v^k))^(1/k)
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, special, stats

MIN_SAMPLES = 50


def fit_weibull_mle(v, calm_threshold: float = 0.0) -> dict:
    v = np.asarray(v, dtype=float)
    finite = v[np.isfinite(v)]
    pos = finite[finite > calm_threshold]
    out = {
        "weibull_method": "mle_loc0",
        "n_fit": int(pos.size),
        "calm_fraction": float(np.mean(finite <= calm_threshold)) if finite.size else float("nan"),
        "weibull_A": float("nan"),
        "weibull_k": float("nan"),
        "fit_ok": False,
        "fit_message": "",
    }
    if pos.size < MIN_SAMPLES:
        out["fit_message"] = f"insufficient samples ({pos.size} < {MIN_SAMPLES})"
        return out
    if np.ptp(pos) <= 1e-9:
        out["fit_message"] = "constant speeds"
        return out
    lnv = np.log(pos)
    mean_ln = lnv.mean()
    # scale for numerical stability
    s = pos.max()
    x = pos / s
    lnx = np.log(x)

    def f(k):
        xk = x ** k
        return np.sum(xk * lnx) / np.sum(xk) - 1.0 / k - lnx.mean()

    try:
        k = optimize.brentq(f, 0.05, 50.0, xtol=1e-10)
    except ValueError as exc:
        out["fit_message"] = f"root not bracketed: {exc}"
        return out
    A = s * (np.mean(x ** k)) ** (1.0 / k)
    out.update(weibull_A=float(A), weibull_k=float(k), fit_ok=True, fit_message="ok")
    _ = mean_ln
    return out


def weibull_mean(A, k):
    return A * special.gamma(1.0 + 1.0 / k)


def weibull_mean_cube(A, k):
    return A ** 3 * special.gamma(1.0 + 3.0 / k)


def weibull_diagnostics(v, A, k, calm_threshold: float = 0.0) -> dict:
    """KS statistic, Weibull-plot R^2, and moment ratios (fit / empirical) on non-calm samples."""
    v = np.asarray(v, dtype=float)
    pos = np.sort(v[np.isfinite(v) & (v > calm_threshold)])
    nan = float("nan")
    if not (pos.size >= MIN_SAMPLES and math.isfinite(A) and math.isfinite(k)):
        return {"ks_stat": nan, "weibull_plot_r2": nan, "mean_ratio_fit_emp": nan, "cube_ratio_fit_emp": nan}
    ks = stats.kstest(pos, "weibull_min", args=(k, 0, A)).statistic
    n = pos.size
    F = (np.arange(1, n + 1) - 0.3) / (n + 0.4)  # Bernard median ranks
    xx = np.log(pos)
    yy = np.log(-np.log(1.0 - F))
    r = np.corrcoef(xx, yy)[0, 1]
    return {
        "ks_stat": float(ks),
        "weibull_plot_r2": float(r * r),
        "mean_ratio_fit_emp": float(weibull_mean(A, k) / pos.mean()),
        "cube_ratio_fit_emp": float(weibull_mean_cube(A, k) / np.mean(pos ** 3)),
    }


def weibull_pdf(v, A, k):
    v = np.asarray(v, dtype=float)
    return (k / A) * (v / A) ** (k - 1) * np.exp(-((v / A) ** k))
