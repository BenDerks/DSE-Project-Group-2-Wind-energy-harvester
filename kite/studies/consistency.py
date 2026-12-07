"""
consistency.py - Output stability of the selected design: distribution of the output over the year
===================================================================================================

Selected design: SELECTED in settings.py (one class, flying heights and F_max). Its power curve
(cycle-averaged power against wind at the mean flying height z̄) comes from the kite model. The
wind at z̄ is the class wind distribution the sizing uses (wind/distributions.py: the mixture of
the Weibull fits of all cells of the class, linear in height between the data heights), here on
a fine grid of WIND_STEP so the output distribution is smooth. So the mean output matches the
sizing (30 kW mean).

    power        : linear between the power-curve points (the wind-bin centres), 0 at the cut-in
                   speed; 0 below cut-in and above cut-out (kite not flying)

The power is the CYCLE-AVERAGED mechanical power at the drum (the model boundary): the swings
within one pumping cycle (about 4 min, reel-in draws power) are not in it.

Result: share of the year in each output bin (POWER_BIN wide up to POWER_MAX, 'not flying'
apart), with the mean and the 1-sigma and 2-sigma levels. The output is far from normally
distributed (a large share at 0 kW and a long tail), so mean - sigma is below 0 kW and the
share of the year within mean +- sigma is not the 68% of a normal distribution; the actual
shares within 1 and 2 sigma are given.

Files (in RESULT_DIR): output_consistency.png, consistency_bins.csv and
consistency_summary.csv.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ..wind.distributions import weibull_bin_probabilities
from ..wind.settings import HEIGHTS
from .settings import C_GREY, C_KITE, POWER_BIN, POWER_MAX, RESULT_DIR, SELECTED
from .cases import _key, make_case
from .style import _style

WIND_STEP = 0.1        # [m/s] width of the fine wind bins (the sizing uses 1 m/s)


def cases_selected():
    """The selected design as a case (one sizing run)."""
    return [make_case(SELECTED['cls'], zmin=SELECTED['zmin'], zmax=SELECTED['zmax'],
                      Fmax=SELECTED['Fmax'])]


def power_from_curve(r, v):
    """
    Cycle-averaged power [W] from the design's power curve.

    Inputs: r = run_case() result of the design; v = wind speed at z̄ [m/s], any shape.
    Output: power [W], same shape; 0 outside cut-in..cut-out.
    """
    vb = np.asarray(r['v'], float)
    Pc = np.asarray(r['Pc'], float)
    fly = np.isfinite(Pc) & (Pc > 0)                     # bins where the kite flies
    P = np.interp(v, np.r_[r['v_in'], vb[fly]], np.r_[0.0, Pc[fly]])   # linear between bins
    v_out = r['v_out'] if r['v_out'] is not None and np.isfinite(r['v_out']) else np.inf
    return np.where((v < r['v_in']) | (v > v_out), 0.0, P)


def fine_wind_distribution(df, cls, z, step=WIND_STEP):
    """
    Class wind distribution at height z on bins of width step: the same mixture of the cells'
    Weibull fits and the same linear interpolation in height as wind.class_distributions() and
    wind.wind_bins(), only on finer bins.

    Inputs: df = classified data, cls = class number, z [m] within the data heights.
    Output: (v [m/s] bin centres, p [-] probability per bin, sums to 1)
    """
    hs = sorted(HEIGHTS)
    if not hs[0] <= z <= hs[-1]:
        raise ValueError(f'z = {z} m is outside the data heights {hs[0]}-{hs[-1]} m')
    g = df[df['wind_class'] == cls]
    v = np.arange(step / 2, 35.0, step)

    def at(h):
        return weibull_bin_probabilities(g[f'h{h}_weibull_A_m_s'], g[f'h{h}_weibull_k'],
                                         centres=v, width=step).mean(axis=0)

    lo = max(h for h in hs if h <= z)
    hi = min(h for h in hs if h >= z)
    p = at(lo) if hi == lo else at(lo) + (at(hi) - at(lo)) * (z - lo) / (hi - lo)
    return v, p / p.sum()


def consistency_metrics(P, p):
    """
    Output distribution from the power per wind bin P [W] and the bin probabilities p [-].
    Output: dict with 'bins' (DataFrame) and 'summary' (dict).
    """
    edges = np.r_[np.arange(0.0, POWER_MAX + 1.0, POWER_BIN), np.inf]
    rows = [dict(output='not flying', low_kW=0.0, high_kW=0.0, share_pct=100 * p[P <= 0].sum())]
    for lo, hi in zip(edges[:-1], edges[1:]):
        share = p[(P > 0) & (P >= lo) & (P < hi)].sum()
        name = f'>= {lo / 1e3:.0f} kW' if np.isinf(hi) else f'{lo / 1e3:.0f}-{hi / 1e3:.0f} kW'
        rows.append(dict(output=name, low_kW=lo / 1e3, high_kW=hi / 1e3, share_pct=100 * share))
    bins = pd.DataFrame(rows)
    bins['hours_per_yr'] = bins['share_pct'] / 100 * 8760

    mean = float(np.sum(p * P))
    std = float(np.sqrt(np.sum(p * (P - mean) ** 2)))
    within = {n: 100 * p[np.abs(P - mean) <= n * std].sum() for n in (1, 2)}
    summary = dict(mean_kW=mean / 1e3, sigma_kW=std / 1e3, sigma_over_mean=std / mean,
                   within_1sigma_pct=within[1], within_2sigma_pct=within[2],
                   not_flying_pct=100 * p[P <= 0].sum(),
                   not_flying_h_yr=8760 * p[P <= 0].sum())
    return dict(bins=bins, summary=summary)


# =====================================================================================
# FIGURE
# =====================================================================================
def fig_output_consistency(res, df):
    """
    Share of the year per output bin with the mean and the 1-sigma and 2-sigma levels.
    Also writes consistency_bins.csv and consistency_summary.csv to the result folder.
    """
    c = cases_selected()[0]
    r = res[_key(c)]
    if not r['feasible']:
        raise ValueError(f'selected design {SELECTED} has no feasible kite up to the area limit')
    v, p = fine_wind_distribution(df, c['cls'], r['zbar'])
    out = consistency_metrics(power_from_curve(r, v), p)
    bins, s = out['bins'], out['summary']

    folder = RESULT_DIR
    folder.mkdir(parents=True, exist_ok=True)
    bins.to_csv(folder / 'consistency_bins.csv', index=False)
    pd.DataFrame([dict(s, S_m2=r['S'], z_bar_m=r['zbar'],
                       model_sigma_over_mean=r['sigma_rel'])]).to_csv(
        folder / 'consistency_summary.csv', index=False)

    # Report figure, half a page wide (3.1 in); the numbers go in the text and the csv files
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    w = POWER_BIN / 1e3
    xs = np.r_[-w, bins['low_kW'].to_numpy()[1:] + w / 2]          # 'not flying' left of 0
    ax.bar(xs, bins['share_pct'], width=0.8 * w, color=[C_GREY] + [C_KITE] * (len(bins) - 1))
    # x axis up to the last bin with output (empty high bins left out)
    last = min(bins['high_kW'][bins['share_pct'] > 0].iloc[-1], POWER_MAX / 1e3 + w)
    ticks = np.arange(0, last + 1, 2 * w)
    ax.set_xticks(np.r_[-w, ticks], ['off'] + [f'{t:.0f}' for t in ticks])
    ax.set_xlim(-1.7 * w, last + 0.5 * w)
    ax.set_ylim(0, bins['share_pct'].max() * 1.12)

    # Mean and the +1 and +2 sigma levels (-1 and -2 sigma lie below 0 kW)
    m, sd = s['mean_kW'], s['sigma_kW']
    for val, lab, ls, lw in [(m, 'mean', '-', 1.0), (m + sd, '+1σ', '--', 0.9),
                             (m + 2 * sd, '+2σ', ':', 1.1)]:
        ax.axvline(val, color='#333333', ls=ls, lw=lw)
        ax.text(val + 2, 0.98, lab, transform=ax.get_xaxis_transform(), fontsize=7,
                va='top', ha='left', color='#333333')

    _style(ax, None, 'cycle-averaged output [kW]', 'share of the year [%]')
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    fig.tight_layout()
    return fig
