"""Wind physics (height conversion, air density, power density), Weibull fit and low-wind events.

Units are SI unless the name says otherwise: speed [m/s], height [m above ground], pressure [Pa],
temperature [K], density [kg/m^3], power density [W/m^2].

Height conversion (ERA5 has hourly wind at 10 m and 100 m only):
    direct              requested height is 10 m or 100 m
    log_interp          10 m < h < 100 m, linear in ln(z) between the two levels (hourly)
    power_law_hourly    h > 100 m, power law with the hourly alpha(t) from 10/100 m
    power_law_median    h > 100 m, power law with the point's median valid alpha (constant)
    power_law_fixed     h > 100 m, power law with an assumed constant alpha

Weibull: maximum likelihood with location 0 on speeds above the calm threshold; calms are reported as
calm_fraction. k solves sum(v^k ln v)/sum(v^k) - 1/k - mean(ln v) = 0 (Cohen 1965), A = mean(v^k)^(1/k).

Low-wind events: a sample is low when V < threshold (strict). NaN samples and timestamp gaps larger than
1.5 x the nominal step split the record; events never bridge a gap. Duration = low samples x step [h].
Events touching a segment edge are censored (true duration may be longer); cause_* says which edge.
The longest event is a resource statistic, not the storage autonomy requirement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, special
from scipy.stats import kstest

from .config import LAPSE_RATE, DensityConfig, ShearConfig

R_D = 287.05  # J/(kg K) dry air gas constant
R_V = 461.5  # J/(kg K) water vapour gas constant
G0 = 9.80665  # m/s^2, standard gravity
Z_LO = 10.0  # ERA5 single-level wind heights [m]
Z_HI = 100.0
MAX_HEIGHT_M = 500.0
MIN_SAMPLES = 50  # minimum non-calm samples for a Weibull fit


def wind_speed(u, v):
    """Horizontal wind speed V = sqrt(u^2 + v^2) [m/s]. NaN propagates."""
    return np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float))


def vapour_pressure_pa(dewpoint_k):
    """Actual vapour pressure from dewpoint (Bolton 1980, over water) [Pa]."""
    td_c = np.asarray(dewpoint_k, dtype=float) - 273.15
    return 611.2 * np.exp(17.67 * td_c / (td_c + 243.5))


def air_density_surface(sp_pa, t2m_k, d2m_k=None):
    """Near-surface air density rho = (p - e)/(R_d T) + e/(R_v T) [kg/m^3]; without dewpoint e = 0 (dry air)."""
    p = np.asarray(sp_pa, dtype=float)
    t = np.asarray(t2m_k, dtype=float)
    e = np.zeros_like(p) if d2m_k is None else vapour_pressure_pa(d2m_k)
    return (p - e) / (R_D * t) + e / (R_V * t)


def density_ratio_with_height(t2m_k, z_m, z_ref_m=2.0, lapse=LAPSE_RATE):
    """rho(z)/rho(z_ref) for a hydrostatic atmosphere with constant lapse rate (assumption).

    T(z) = T_ref - lapse (z - z_ref);  rho(z)/rho_ref = (T/T_ref)^(g/(R_d lapse) - 1).
    """
    t_ref = np.asarray(t2m_k, dtype=float)
    t_z = t_ref - lapse * (z_m - z_ref_m)
    expo = G0 / (R_D * lapse) - 1.0
    return (t_z / t_ref) ** expo


def power_density(rho, v):
    """Instantaneous wind power density 0.5 rho V^3 [W/m^2]."""
    return 0.5 * np.asarray(rho, dtype=float) * np.asarray(v, dtype=float) ** 3


def shear_exponent(v_lo, v_hi, z_lo=Z_LO, z_hi=Z_HI, v_min=1.0):
    """Hourly power-law exponent alpha = ln(V_hi/V_lo)/ln(z_hi/z_lo); NaN where a speed is below v_min or missing."""
    v_lo = np.asarray(v_lo, dtype=float)
    v_hi = np.asarray(v_hi, dtype=float)
    ok = (v_lo >= v_min) & (v_hi >= v_min) & np.isfinite(v_lo) & np.isfinite(v_hi)
    alpha = np.full(v_lo.shape, np.nan)
    alpha[ok] = np.log(v_hi[ok] / v_lo[ok]) / np.log(z_hi / z_lo)
    return alpha


def log_interp(v_lo, v_hi, z, z_lo=Z_LO, z_hi=Z_HI):
    """Speed linear in ln(z) between two levels (interpolation only)."""
    w = np.log(z / z_lo) / np.log(z_hi / z_lo)
    return np.asarray(v_lo, float) + (np.asarray(v_hi, float) - np.asarray(v_lo, float)) * w


@dataclass
class HeightResult:
    speed: np.ndarray
    rho: np.ndarray
    info: dict = field(default_factory=dict)


def convert_to_height(raw: pd.DataFrame, height_m: float, shear: ShearConfig, dens: DensityConfig) -> HeightResult:
    """Hourly wind speed and air density at height_m from a raw ERA5 frame (u10, v10, u100, v100; optional sp, t2m, d2m,
    blh). `info` records the method, parameters and validity flags. Never modifies `raw`."""
    h = float(height_m)
    if not (Z_LO <= h <= MAX_HEIGHT_M):
        raise ValueError(f"height_m must be within [{Z_LO}, {MAX_HEIGHT_M}] m AGL, got {h}")
    v10 = wind_speed(raw["u10"], raw["v10"])
    v100 = wind_speed(raw["u100"], raw["v100"])
    info: dict = {"height_m": h, "source_heights_m": [Z_LO, Z_HI]}

    alpha = shear_exponent(v10, v100, v_min=shear.v_min_m_s)
    valid_alpha = alpha[np.isfinite(alpha) & (alpha >= shear.alpha_valid_min) & (alpha <= shear.alpha_valid_max)]
    alpha_median = float(np.median(valid_alpha)) if valid_alpha.size else float("nan")
    info.update(
        alpha_median=alpha_median,
        alpha_p10=float(np.percentile(valid_alpha, 10)) if valid_alpha.size else float("nan"),
        alpha_p90=float(np.percentile(valid_alpha, 90)) if valid_alpha.size else float("nan"),
        frac_alpha_undefined=float(np.mean(~np.isfinite(alpha))) if alpha.size else float("nan"),
        frac_alpha_out_of_range=float(np.mean(np.isfinite(alpha) & ((alpha < shear.alpha_valid_min) | (alpha > shear.alpha_valid_max)))) if alpha.size else float("nan"),
    )

    if h == Z_LO:
        speed, method, extrap = v10, "direct", False
    elif h == Z_HI:
        speed, method, extrap = v100, "direct", False
    elif h < Z_HI:
        speed, method, extrap = log_interp(v10, v100, h), "log_interp", False
    else:
        extrap = True
        ratio = np.log(h / Z_HI)
        if shear.method == "power_law_fixed":
            a = np.full(v100.shape, shear.alpha_fixed)
            info["alpha_source"] = "assumed_constant"
            frac_fallback = 0.0
        else:
            fallback = alpha_median if np.isfinite(alpha_median) else shear.alpha_fixed
            info["alpha_fallback_value"] = fallback
            info["alpha_fallback_is_assumed"] = not np.isfinite(alpha_median)
            if shear.method == "power_law_median":
                a = np.full(v100.shape, fallback)
                info["alpha_source"] = "estimated_point_median"
                frac_fallback = 0.0
            elif shear.method == "power_law_hourly":
                ok = np.isfinite(alpha) & (alpha >= shear.alpha_valid_min) & (alpha <= shear.alpha_valid_max)
                a = np.where(ok, alpha, fallback)
                info["alpha_source"] = "estimated_hourly"
                frac_fallback = float(np.mean(~ok & np.isfinite(v100))) if v100.size else 0.0
            else:
                raise ValueError(f"unknown shear method {shear.method!r}")
        info["frac_hours_alpha_fallback"] = frac_fallback
        speed = v100 * np.exp(a * ratio)
        method = shear.method
    info["height_method"] = method
    info["extrapolated"] = bool(extrap)
    if "blh" in raw.columns:
        blh = np.asarray(raw["blh"], dtype=float)
        info["frac_hours_height_above_blh"] = float(np.nanmean(h > blh)) if np.isfinite(blh).any() else float("nan")
    else:
        info["frac_hours_height_above_blh"] = float("nan")

    have_thermo = all(c in raw.columns for c in ("sp", "t2m")) and np.isfinite(raw["sp"]).any()
    if dens.method in ("era5_moist_hydrostatic", "era5_dry_hydrostatic") and have_thermo:
        moist = dens.method == "era5_moist_hydrostatic" and "d2m" in raw.columns
        rho_s = air_density_surface(raw["sp"], raw["t2m"], raw["d2m"] if moist else None)
        rho = rho_s * density_ratio_with_height(raw["t2m"], h, lapse=dens.lapse_rate_k_per_m)
        info["density_method"] = "era5_moist_hydrostatic" if moist else "era5_dry_hydrostatic"
    else:
        rho = np.full(v100.shape, dens.rho_constant)
        info["density_method"] = "constant_assumed"
        info["rho_constant"] = dens.rho_constant
    return HeightResult(speed=np.asarray(speed, float), rho=np.asarray(rho, float), info=info)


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
    s = pos.max()  # scaled by the maximum for numerical stability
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
    ks = kstest(pos, "weibull_min", args=(k, 0, A)).statistic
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


def _segments(times: np.ndarray, valid: np.ndarray, step_ns: int):
    """(start_idx, end_idx_exclusive) of contiguous valid runs."""
    n = len(times)
    if n == 0:
        return []
    brk = np.zeros(n, dtype=bool)
    if n > 1:
        dt = np.diff(times.astype("int64"))
        brk[1:] = dt > 1.5 * step_ns
    # a run starts at a valid sample whose predecessor is invalid or separated by a gap
    v = valid.astype(bool)
    prev_ok = np.zeros(n, dtype=bool)
    prev_ok[1:] = v[:-1] & ~brk[1:]
    starts = np.where(v & ~prev_ok)[0]
    next_ok = np.zeros(n, dtype=bool)
    next_ok[:-1] = v[1:] & ~brk[1:]
    ends = np.where(v & ~next_ok)[0] + 1
    return list(zip(starts.tolist(), ends.tolist()))


def nominal_step_ns(times) -> int:
    t = np.asarray(times, dtype="datetime64[ns]").astype("int64")
    if t.size < 2:
        return 3600 * 10**9
    return int(np.median(np.diff(t)))


def low_wind_events(times, v, threshold: float) -> pd.DataFrame:
    times = np.asarray(times, dtype="datetime64[ns]")
    v = np.asarray(v, dtype=float)
    step = nominal_step_ns(times)
    step_h = step / 3.6e12
    valid = np.isfinite(v)
    rows = []
    n = len(v)
    for s, e in _segments(times, valid, step):
        low = v[s:e] < threshold
        if not low.any():
            continue
        d = np.diff(np.concatenate([[0], low.astype(np.int8), [0]]))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        for a, b in zip(starts, ends):
            gs, ge = s + a, s + b  # global idx, ge exclusive
            cs = a == 0
            ce = b == (e - s)
            rows.append(
                {
                    "start": times[gs],
                    "end": times[ge - 1],
                    "n_samples": int(b - a),
                    "duration_h": float((b - a) * step_h),
                    "censored_start": bool(cs),
                    "censored_end": bool(ce),
                    "cause_start": ("record_start" if gs == 0 else "gap") if cs else "",
                    "cause_end": ("record_end" if ge == n else "gap") if ce else "",
                }
            )
    cols = ["start", "end", "n_samples", "duration_h", "censored_start", "censored_end", "cause_start", "cause_end"]
    return pd.DataFrame(rows, columns=cols)


def summarise_events(ev: pd.DataFrame, v, threshold: float) -> dict:
    v = np.asarray(v, dtype=float)
    fin = v[np.isfinite(v)]
    out = {
        "low_threshold_m_s": float(threshold),
        "frac_below_threshold": float(np.mean(fin < threshold)) if fin.size else float("nan"),
        "n_low_events": int(len(ev)),
        "max_low_event_h": 0.0,
        "max_low_event_uncensored_h": 0.0,
        "max_low_event_is_censored": False,
        "mean_low_event_h": 0.0,
        "p95_low_event_h": 0.0,
        "n_low_events_ge_24h": 0,
        "n_low_events_ge_72h": 0,
    }
    if len(ev) == 0:
        return out
    d = ev["duration_h"].to_numpy()
    cens = (ev["censored_start"] | ev["censored_end"]).to_numpy()
    imax = int(np.argmax(d))
    out.update(
        max_low_event_h=float(d.max()),
        max_low_event_uncensored_h=float(d[~cens].max()) if (~cens).any() else 0.0,
        max_low_event_is_censored=bool(cens[imax]),
        mean_low_event_h=float(d.mean()),
        p95_low_event_h=float(np.percentile(d, 95)),
        n_low_events_ge_24h=int((d >= 24).sum()),
        n_low_events_ge_72h=int((d >= 72).sum()),
    )
    return out


def rolling_worst(times, v, pd_inst, threshold: float, window_days: float = 182.0) -> dict:
    """Worst rolling window (182 d ~ six months) of mean speed, mean power density and fraction of time below
    threshold. Windows need >= 90 % valid samples to count."""
    nan = float("nan")
    out = {
        "rolling_window_days": window_days,
        "worst_window_mean_speed_m_s": nan,
        "worst_window_mean_speed_start": None,
        "worst_window_mean_pd_w_m2": nan,
        "worst_window_frac_below": nan,
        "n_rolling_windows": 0,
    }
    s = pd.DataFrame({"v": np.asarray(v, float), "p": np.asarray(pd_inst, float)}, index=pd.DatetimeIndex(times))
    s["low"] = np.where(np.isfinite(s["v"]), (s["v"] < threshold).astype(float), np.nan)
    daily_sum = s.resample("1D").sum(min_count=1)
    daily_cnt = s["v"].resample("1D").count()
    n_days = int(round(window_days))
    if len(daily_cnt) < n_days:
        return out
    step = nominal_step_ns(times)
    per_day = 86400e9 / step
    cs = daily_sum.fillna(0).rolling(n_days).sum()
    cc = daily_cnt.rolling(n_days).sum()
    ok = cc >= 0.9 * n_days * per_day
    if not ok.any():
        return out
    mv = (cs["v"] / cc)[ok]
    mp = (cs["p"] / cc)[ok]
    ml = (cs["low"] / cc)[ok]
    i = mv.idxmin()
    out.update(
        worst_window_mean_speed_m_s=float(mv.min()),
        worst_window_mean_speed_start=str((i - pd.Timedelta(days=n_days - 1)).date()),
        worst_window_mean_pd_w_m2=float(mp.min()),
        worst_window_frac_below=float(ml.max()),
        n_rolling_windows=int(ok.sum()),
    )
    return out
