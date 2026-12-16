"""
figures_summary.py - Final summary: the best design per wind class
==================================================================

Candidates: selection.py. Best design = smallest kite area.
Output in RESULT_DIR: best_designs.png (kite area per class) + best_designs.csv (full table).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import wind as da
from .settings import C_GREY, C_KITE, RESULT_DIR, S_MAX
from .cases import N_CLASSES, _key, cases_per_class
from .selection import candidate_cases
from .style import _style, short_label


def cases_best():
    """Design cases that compete for the best design."""
    return candidate_cases()


def best_designs(res, df=None):
    """
    One row per wind class: the baseline kite area and the best (smallest) design with its
    metrics.
    Output: DataFrame; design columns are NaN for classes where no design reaches the target.
    """
    shares = da.class_summary(df).set_index('wind_class')['share_points_pct'] if df is not None else {}
    cases = cases_best()
    rows = []
    for c in range(1, N_CLASSES + 1):
        base = res[_key(cases_per_class()[c - 1])]
        options = [res[_key(k)] for k in cases if k['cls'] == c]
        feasible = [r for r in options if r['feasible']]
        row = dict(wind_class=da.CLASS_NAMES[c - 1], share_cells_pct=shares.get(c, np.nan),
                   designs_compared=len(options),
                   S_baseline_m2=base['S'] if base['feasible'] else np.nan)
        if feasible:
            b = min(feasible, key=lambda r: r['S'])
            row.update(z_min_m=b['case']['zmin'], z_max_m=b['case']['zmax'],
                       F_max_kN=b['case']['Fmax'] / 1e3, S_m2=b['S'], A_flat_m2=b['A'],
                       kite_mass_kg=b['m'], tether_mass_kg=b['mt_tot'],
                       total_mass_kg=b['m'] + b['mt_tot'], tether_diameter_mm=b['dt'] * 1e3,
                       tether_length_m=b['rmax'], v_in_m_s=b['v_in'], v_out_m_s=b['v_out'],
                       capacity_factor=b['CF'],
                       loading_factor=b['LF'], kite_life_yr=b['kite_life_yr'])
        rows.append(row)
    return pd.DataFrame(rows)


def fig_best_designs(res, df=None):
    """
    Final summary: kite area of the best (smallest) design per wind class, sized for half a
    report page (3.1 in wide, two figures side by side). Classes without a design up to S_MAX
    are marked; each tick gives the bin's wind-speed range. Full table: best_designs.csv.
    """
    t = best_designs(res, df)
    out = RESULT_DIR
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / 'best_designs.csv', index=False)

    x = np.arange(1, N_CLASSES + 1)
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    ax.bar(x, t['S_m2'], 0.65, color=C_KITE)
    for xi, s in zip(x, t['S_m2']):
        if np.isfinite(s):
            ax.text(xi, s + 3, f'{s:.0f}', ha='center', va='bottom', fontsize=7)
        else:
            ax.text(xi, 6, f'none ≤ {S_MAX:.0f} m²', ha='center', va='bottom', fontsize=7,
                    color=C_GREY, rotation=90)
    ax.set_xlim(0.4, N_CLASSES + 0.6)
    ax.set_ylim(0, np.nanmax(t['S_m2']) * 1.15)
    # Bin number on top, its range of mean wind speed at CLASS_HEIGHT below
    ranges = [n.split(': ')[1].replace(' m/s', '').replace('-', '–').replace('>= ', '≥').replace('< ', '<')
              for n in da.CLASS_NAMES]
    ax.set_xticks(x, ranges, fontsize=7, rotation=90, ha='right', va='center', rotation_mode='anchor')
    top = ax.secondary_xaxis('top')
    top.set_xticks(x, [f'B{c}' for c in x], fontsize=7)
    top.tick_params(length=0, pad=1)
    top.spines['top'].set_visible(False)
    ax.tick_params(axis='y', labelsize=7)
    _style(ax, None, f'mean wind speed at {da.CLASS_HEIGHT} m [m/s]', 'projected kite area [m²]')
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    fig.tight_layout()
    return fig
