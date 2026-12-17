"""
consistency.py - Output stability of the turbine design: distribution of the output over the year
==================================================================================================

The turbine counterpart of kite/studies/consistency.py, with the same output bins, statistics
and figure style, so the two figures can be put side by side.

Design: turbine/design_options/turbine_options.py (rotor diameter, hub height). Power model as
in power_output.py:

    power        : 0.5 * rho * v^3 * Cp * swept area, 0 below cut-in and above cut-out
                   (aerodynamic rotor power, no drivetrain losses, no rated-power cap unless
                   RATED_POWER is set below)

Sites: the reference cells of power_output.py, i.e. the turbine-site cells with a mean wind
speed at hub height of REFERENCE_SPEED to REFERENCE_SPEED + REFERENCE_WIDTH (6-6.5 m/s), the
cells behind the 30 kW mean of the trade-off. The wind at hub height is the mixture of the
Weibull fits of these cells (each cell with its own air density), on a fine grid of WIND_STEP
so the output distribution is smooth, as for the kite. The mean therefore differs slightly from
power_output.py, which uses 1 m/s bins.

Result: share of the year in each output bin (POWER_BIN wide up to POWER_MAX, 'off' apart), with
the mean and the 1-sigma and 2-sigma levels, as for the kite.

Run:  python turbine/run.py consistency
Files (in RESULT_DIR): output_consistency.png, consistency_bins.csv and consistency_summary.csv.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from design_options.turbine_options import HAWT_SPACE          # noqa: E402
from analysis.generate_designs import generate_designs        # noqa: E402


# =====================================================================================
# SETTINGS - keep the model values in line with power_output.py
# =====================================================================================
ROOT = HERE.parent                                 # repo root, where the wind data file is
RESULT_DIR = HERE / 'outputs' / 'results'

CP = 0.4                     # [-] power coefficient (power_output.py)
CUT_IN = 3.0                 # [m/s] (power_output.py; NPS 100C-21 brochure)
CUT_OUT = 25.0               # [m/s] (power_output.py; NPS 100C-21 brochure)
SHEAR = 0.143                # [-] power-law exponent from 40 m to hub height (power_output.py)
REFERENCE_SPEED = 6.0        # [m/s] reference cells: mean hub-height wind from this value ...
REFERENCE_WIDTH = 0.5        # [m/s] ... up to this much higher (power_output.py)
RATED_POWER = None           # [W] cap on the output; None = no cap, as in power_output.py

WIND_STEP = 0.1              # [m/s] width of the fine wind bins (power_output.py uses 1 m/s)
POWER_BIN = 20e3             # [W] width of the output bins (same as the kite)
POWER_MAX = 200e3            # [W] last bin edge; higher output goes in the top bin

C_TURBINE = '#2b6cb0'        # same colours as the kite figure
C_GREY = '#9a9a9a'


# =====================================================================================
# MODEL
# =====================================================================================
def reference_cells(df, design):
    """Turbine-site cells whose mean wind at hub height is in the reference band."""
    scale = (design['hub_height'] / 40) ** SHEAR
    v_hub = df['h40_mean_speed_m_s'] * scale
    ref = (v_hub >= REFERENCE_SPEED) & (v_hub < REFERENCE_SPEED + REFERENCE_WIDTH)
    return df[ref], scale


def hourly_output(cells, design, scale, step=WIND_STEP):
    """
    Output per wind bin and cell, with the probability of each.

    Inputs: cells = reference cells, design = turbine design, scale = 40 m -> hub height factor.
    Output: (P [W], w [-]) arrays of shape (cells, wind bins); w sums to 1 over everything, so
            every cell has the same weight, as in the mean of power_output.py.
    """
    v = np.arange(step / 2, 35.0, step)[None, :]
    A = cells['h40_weibull_A_m_s'].to_numpy()[:, None] * scale
    k = cells['h40_weibull_k'].to_numpy()[:, None]
    p = np.exp(-((v - step / 2) / A) ** k) - np.exp(-((v + step / 2) / A) ** k)
    p = p / p.sum(axis=1, keepdims=True)
    rho = cells['h40_mean_air_density_kg_m3'].to_numpy()[:, None]
    area = np.pi * design['rotor_diameter'] ** 2 / 4
    P = 0.5 * rho * v ** 3 * CP * area * ((v > CUT_IN) & (v < CUT_OUT))
    if RATED_POWER is not None:
        P = np.minimum(P, RATED_POWER)
    return P, p / len(cells)


def consistency_metrics(P, p):
    """
    Output distribution from the power P [W] and the probabilities p [-] (same shape).
    Output: dict with 'bins' (DataFrame) and 'summary' (dict). Same as the kite version.
    """
    P, p = P.ravel(), p.ravel()
    edges = np.r_[np.arange(0.0, POWER_MAX + 1.0, POWER_BIN), np.inf]
    rows = [dict(output='off', low_kW=0.0, high_kW=0.0, share_pct=100 * p[P <= 0].sum())]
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
                   off_pct=100 * p[P <= 0].sum(), off_h_yr=8760 * p[P <= 0].sum())
    return dict(bins=bins, summary=summary)


def median_cell_sigma_over_mean(P, p):
    """Median over the cells of each cell's own sigma/mean (the metric printed by power_output.py)."""
    w = p / p.sum(axis=1, keepdims=True)
    m = np.sum(w * P, axis=1)
    s = np.sqrt(np.sum(w * (P - m[:, None]) ** 2, axis=1))
    return float(np.median(s / m))


# =====================================================================================
# FIGURE - same layout as kite/studies/consistency.py
# =====================================================================================
def _style(ax, xlabel, ylabel):
    ax.grid(axis='y', color='#e5e5e5', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def fig_output_consistency(bins, s):
    """Share of the year per output bin with the mean and the 1-sigma and 2-sigma levels."""
    fig, ax = plt.subplots(figsize=(3.1, 2.4))           # half a page wide, as the kite figure
    w = POWER_BIN / 1e3
    xs = np.r_[-w, bins['low_kW'].to_numpy()[1:] + w / 2]          # 'off' left of 0
    ax.bar(xs, bins['share_pct'], width=0.8 * w,
           color=[C_GREY] + [C_TURBINE] * (len(bins) - 1))

    # x axis up to the last bin with output; the top bin (>= POWER_MAX) gets its own label
    has_top = bins['share_pct'].iloc[-1] > 0
    last = POWER_MAX / 1e3 + w if has_top else bins['high_kW'][bins['share_pct'] > 0].iloc[-1]
    ticks = np.arange(0, (POWER_MAX / 1e3 if has_top else last + 1), 2 * w)
    pos, labels = np.r_[-w, ticks], ['off'] + [f'{t:.0f}' for t in ticks]
    if has_top:
        pos, labels = np.r_[pos, POWER_MAX / 1e3 + w / 2], labels + [f'{POWER_MAX / 1e3:.0f}+']
    ax.set_xticks(pos, labels)
    ax.set_xlim(-1.7 * w, last + 0.5 * w)
    ax.set_ylim(0, bins['share_pct'].max() * 1.12)

    # Mean and the +1 and +2 sigma levels (-1 and -2 sigma lie below 0 kW)
    m, sd = s['mean_kW'], s['sigma_kW']
    for val, lab, ls, lw in [(m, 'mean', '-', 1.0), (m + sd, '+1σ', '--', 0.9),
                             (m + 2 * sd, '+2σ', ':', 1.1)]:
        ax.axvline(val, color='#333333', ls=ls, lw=lw)
        ax.text(val + 2, 0.98, lab, transform=ax.get_xaxis_transform(), fontsize=7,
                va='top', ha='left', color='#333333')

    _style(ax, 'rotor output [kW]', 'share of the year [%]')
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    fig.tight_layout()
    return fig


# =====================================================================================
# MAIN
# =====================================================================================
def main():
    df = pd.read_csv(ROOT / 'wind_results_2024.csv')
    df = df[df['turbine_site']]
    design = generate_designs('HAWT', HAWT_SPACE)[0]
    cells, scale = reference_cells(df, design)
    if cells.empty:
        raise ValueError('no turbine-site cells in the reference band')

    P, p = hourly_output(cells, design, scale)
    out = consistency_metrics(P, p)
    bins, s = out['bins'], out['summary']

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    bins.to_csv(RESULT_DIR / 'consistency_bins.csv', index=False)
    pd.DataFrame([dict(s, n_cells=len(cells), D_m=design['rotor_diameter'],
                       hub_height_m=design['hub_height'],
                       rated_power_kW=None if RATED_POWER is None else RATED_POWER / 1e3,
                       median_cell_sigma_over_mean=median_cell_sigma_over_mean(P, p))]).to_csv(
        RESULT_DIR / 'consistency_summary.csv', index=False)

    fig = fig_output_consistency(bins, s)
    fig.savefig(RESULT_DIR / 'output_consistency.png', dpi=150)
    plt.close(fig)

    print(f"{len(cells)} reference cells, {design['rotor_diameter']} m rotor, "
          f"{design['hub_height']} m hub")
    print(f"mean {s['mean_kW']:.1f} kW, sigma {s['sigma_kW']:.1f} kW, "
          f"sigma/mean {s['sigma_over_mean']:.2f}, off {s['off_h_yr']:.0f} h/yr")
    print(f"saved {RESULT_DIR / 'output_consistency.png'}")


if __name__ == '__main__':
    main()
