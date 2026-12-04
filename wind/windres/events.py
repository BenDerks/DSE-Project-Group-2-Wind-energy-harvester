"""Low-wind event detection and rolling-window statistics.

Definitions (also in docs/METHODS.md):
  * A sample is LOW when V < threshold (strict). V == threshold is NOT low.
  * Missing samples (NaN) and timestamp gaps larger than 1.5 x the nominal step split the record
    into contiguous segments. Events never bridge a gap.
  * Event duration = number of low samples x nominal step [h]. With hourly data, each sample
    represents one hour; sub-hourly lulls/gusts are not resolved.
  * censored_start / censored_end: the event touches a segment edge (record start/end or a gap),
    so its true duration may be longer than reported. `cause_*` says which.
  * The longest low-wind event is a RESOURCE statistic. It is not the storage autonomy requirement,
    which depends on the power curve, load, losses, state of charge and recharge between events.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _segments(times: np.ndarray, valid: np.ndarray, step_ns: int):
    """Yield (start_idx, end_idx_exclusive) of contiguous valid runs."""
    n = len(times)
    if n == 0:
        return []
    brk = np.zeros(n, dtype=bool)
    if n > 1:
        dt = np.diff(times.astype("int64"))
        brk[1:] = dt > 1.5 * step_ns
    # vectorised: a run starts at a valid sample whose predecessor is invalid or separated by a gap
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
    """Worst rolling window (default 182 d ~ six months) of mean speed, mean power density and
    fraction of time below threshold. Windows need >= 90 % valid samples to count."""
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
