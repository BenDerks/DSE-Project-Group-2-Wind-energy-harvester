"""
sensitivity.py - Sensitivity of the kite sizing to the model parameters (validation)
====================================================================================

The selected design (SELECTED in kite/studies/settings.py: wind class, flying heights, F_max,
target mean power) is sized again with one model parameter at a time at a low and at a high
value. The figure shows how much the kite area changes, so it shows which uncertain inputs the
design depends on most. Each range and its source are listed in SENSITIVITY below.

    python verification/kite/sensitivity.py                 figure and table
    python verification/kite/sensitivity.py --workers 4     number of parallel processes
    python verification/kite/sensitivity.py --fresh         ignore cached results
    python verification/kite/sensitivity.py --redraw        only redraw from sensitivity.csv

OUTPUT (verification/kite/outputs/)
    9_sensitivity.png    the figure (as the other verification figures)
    9_sensitivity.pdf    the same figure for the report (vector, 6.3 in wide)
    9_sensitivity_half.png/.pdf  compact version for half the text width (3.1 in), to place
                         next to 7_products_half in the report; the design note is left out
                         (put it in the caption)
    sensitivity.csv      baseline, low and high value, kite area and change per parameter

Results are cached with the design studies (kite/outputs/kite_cache.pkl), so a second run only
redraws. Run time: 15 sizings, about a minute with numba.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                                     # kite package

import matplotlib                                                 # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402

from kite import wind as da                                       # noqa: E402
from kite.model import P                                          # noqa: E402
from kite.studies import _key, make_case, run_cases               # noqa: E402
from kite.studies.settings import SELECTED, SITE_ELEVATION, WORKERS  # noqa: E402

OUT = Path(__file__).resolve().parent / 'outputs'

# One model parameter at a time, all others at their baseline value in kite.model.P.
# (key in P, low value, high value, label, unit shown, divisor for display)
SENSITIVITY = [
    # TU Delft V3 kite, 1.15 kg/m2 (Schelbergen et al. 2020, Table 4) and Cayon et al. 2026,
    # Table 1 (2.0 kg/m2); the baseline 1.32 is the average of three flown kites
    ('w',      1.15,  2.0,   'Kite mass per area',               'kg/m²', 1.0),
    # about +-10% around 0.9 (Schelbergen et al. 2020, Table 4)
    ('CLo',    0.8,   1.0,   'Lift coefficient, reel-out',       '',      1.0),
    # L/D 5.0, measured peak (Oehler & Schmehl 2019), and L/D 3.6, traction average
    # (van der Vlugt et al. 2019), with C_L 0.9
    ('CDko',   0.18,  0.25,  'Drag coefficient, reel-out',       '',      1.0),
    # half and double the baseline of 1 m/s
    ('vmin',   0.5,   2.0,   'Minimum reeling speed',            'm/s',   1.0),
    # +-20% around 10 m/s (Schelbergen et al. 2020, Table 4)
    ('vmax',   8.0,   12.0,  'Maximum reeling speed',            'm/s',   1.0),
    # +-5 deg around 25 deg (Schelbergen et al. 2020, Table 5)
    ('beta_o', 20.0,  30.0,  'Reel-out elevation angle',         '°',     1.0),
    # +-20% around 0.7 GPa (Joshi et al. 2024, Table 4); sets the tether diameter and mass
    ('sigma',  5.6e8, 8.4e8, 'Tether allowable stress',          'GPa',   1e9),
]
C_LOW, C_HIGH = '#9ecae1', '#2b6cb0'
# Short labels for the half-width figure (fig_sensitivity_half)
SHORT = dict(w='Kite mass', CLo='Lift coef.', CDko='Drag coef.', vmin='Min. reeling speed',
             vmax='Max. reeling speed', beta_o='Elevation angle', sigma='Tether stress')


def selected_case(**params):
    """The selected design as a case, with optional changes to the model parameters."""
    return make_case(SELECTED['cls'], zmin=SELECTED['zmin'], zmax=SELECTED['zmax'],
                     Fmax=SELECTED['Fmax'], **params)


def cases():
    """Baseline plus one low and one high case per parameter."""
    out = [selected_case()]
    for key, lo, hi, *_ in SENSITIVITY:
        out += [selected_case(**{key: lo}), selected_case(**{key: hi})]
    return out


def table(res):
    """One row per parameter: values, kite areas and changes [%] (NaN if not feasible)."""
    base = res[_key(selected_case())]
    rows = []
    for key, lo, hi, label, unit, div in SENSITIVITY:
        S = {}
        for name, val in (('low', lo), ('high', hi)):
            r = res[_key(selected_case(**{key: val}))]
            S[name] = r['S'] if r['feasible'] else np.nan
        rows.append(dict(parameter=key, label=label, unit=unit,
                         baseline=P[key] / div, low=lo / div, high=hi / div,
                         S_baseline_m2=base['S'], S_low_m2=S['low'], S_high_m2=S['high'],
                         change_low_pct=100 * (S['low'] / base['S'] - 1),
                         change_high_pct=100 * (S['high'] / base['S'] - 1)))
    return pd.DataFrame(rows)


def _fmt(v):
    return f'{v:g}'


def _unit(u):
    return '' if not u else (u if u == '°' else ' ' + u)


def fig_sensitivity(t, res):
    """
    Tornado chart for the report (6.3 in wide): change in kite area per parameter, largest
    effect on top. Each row names the parameter and its baseline value; each bar ends in the
    value that produced it.
    """
    t = t.assign(effect=t[['change_low_pct', 'change_high_pct']].abs().max(axis=1))
    t = t.sort_values('effect').reset_index(drop=True)
    n = len(t)
    fig, ax = plt.subplots(figsize=(6.3, 0.42 * n + 1.0))
    y = np.arange(n)
    h = 0.36
    ax.barh(y + h / 2, t['change_low_pct'], h, color=C_LOW, label='low value')
    ax.barh(y - h / 2, t['change_high_pct'], h, color=C_HIGH, label='high value')

    lim = np.nanmax(np.abs(t[['change_low_pct', 'change_high_pct']].to_numpy()))
    pad = 0.02 * lim
    for yi, r in t.iterrows():
        for dy, val, d in ((h / 2, r['low'], r['change_low_pct']), (-h / 2, r['high'], r['change_high_pct'])):
            if not np.isfinite(d):
                ax.text(pad, yi + dy, f'{_fmt(val)}: not feasible', va='center', ha='left', fontsize=7)
                continue
            ax.text(d + (pad if d >= 0 else -pad), yi + dy, _fmt(val), va='center',
                    ha='left' if d >= 0 else 'right', fontsize=7)
    labels = [f"{r['label']}\n(baseline {_fmt(r['baseline'])}{_unit(r['unit'])})"
              for _, r in t.iterrows()]
    ax.set_yticks(y, labels, fontsize=7)
    ax.axvline(0, color='#555555', lw=0.8)
    ax.set_xlim(-1.25 * lim, 1.25 * lim)
    ax.set_ylim(-0.7, n - 0.3)
    ax.tick_params(axis='x', labelsize=7)
    ax.set_xlabel('change in kite area [%]', fontsize=8)
    ax.grid(axis='x', color='#e5e5e5', lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='lower right')

    base = res[_key(selected_case())]
    rng = da.CLASS_NAMES[SELECTED['cls'] - 1].split(': ')[1].replace('-', '–')
    fig.text(0.0, 0.0, f"Selected design: wind bin B{SELECTED['cls']} ({rng} at {da.CLASS_HEIGHT} m), "
             f"flying at {SELECTED['zmin']:.0f}–{SELECTED['zmax']:.0f} m, "
             f"$F_\\mathrm{{max}}$ = {SELECTED['Fmax'] / 1e3:.0f} kN, "
             f"{base['case']['P_target'] / 1e3:.0f} kW mean power.\n"
             f"Kite area with all parameters at their baseline value: {base['S']:.0f} m².",
             fontsize=7, color='#666666', ha='left', va='top', transform=fig.transFigure)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def fig_sensitivity_half(t):
    """
    Compact tornado chart for half the text width (3.1 in x 2.9 in): same content as
    fig_sensitivity(), but with shorter labels and no design note, so it can be placed next to
    7_products_half. Fonts are 7-8 pt at the printed size.
    """
    t = t.assign(effect=t[['change_low_pct', 'change_high_pct']].abs().max(axis=1))
    t = t.sort_values('effect').reset_index(drop=True)
    n = len(t)
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    y = np.arange(n)
    h = 0.38
    ax.barh(y + h / 2, t['change_low_pct'], h, color=C_LOW, label='low value')
    ax.barh(y - h / 2, t['change_high_pct'], h, color=C_HIGH, label='high value')

    lim = np.nanmax(np.abs(t[['change_low_pct', 'change_high_pct']].to_numpy()))
    pad = 0.02 * lim
    for yi, r in t.iterrows():
        for dy, val, d in ((h / 2, r['low'], r['change_low_pct']), (-h / 2, r['high'], r['change_high_pct'])):
            if not np.isfinite(d):
                ax.text(pad, yi + dy, f'{_fmt(val)}: n.f.', va='center', ha='left', fontsize=7)
                continue
            ax.text(d + (pad if d >= 0 else -pad), yi + dy, _fmt(val), va='center',
                    ha='left' if d >= 0 else 'right', fontsize=7)
    labels = [f"{SHORT.get(r['parameter'], r['label'])} ({_fmt(r['baseline'])}{_unit(r['unit'])})"
              for _, r in t.iterrows()]
    ax.set_yticks(y, labels, fontsize=7.5)
    ax.axvline(0, color='#555555', lw=0.7)
    ax.set_xlim(-1.35 * lim, 1.35 * lim)
    ax.set_ylim(-0.7, n - 0.3)
    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('change in kite area [%]', fontsize=8)
    ax.grid(axis='x', color='#e5e5e5', lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='lower center', bbox_to_anchor=(0.5, 1.0),
              ncol=2, handlelength=1.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    return fig


def _save_half(t):
    fig = fig_sensitivity_half(t)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'9_sensitivity_half.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f'saved {OUT / "9_sensitivity_half.png"} and .pdf')


def main():
    parser = argparse.ArgumentParser(description='Sensitivity of the kite sizing')
    parser.add_argument('--workers', type=int, default=WORKERS, help='parallel processes')
    parser.add_argument('--fresh', action='store_true', help='ignore the cache and recompute')
    parser.add_argument('--redraw', action='store_true',
                        help='only redraw the half-width figure from sensitivity.csv')
    args = parser.parse_args()

    if args.redraw:
        t = pd.read_csv(OUT / 'sensitivity.csv')
        _save_half(t.assign(unit=t['unit'].fillna('')))
        return

    df = da.assign_classes(da.load_data())
    dist = da.class_distributions(df)
    SITE_ELEVATION.update(da.class_elevations(df))
    res = run_cases(cases(), dist, workers=args.workers, fresh=args.fresh)

    OUT.mkdir(parents=True, exist_ok=True)
    t = table(res)
    t.to_csv(OUT / 'sensitivity.csv', index=False)
    fig = fig_sensitivity(t, res)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'9_sensitivity.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    _save_half(t)
    print(t[['parameter', 'low', 'high', 'change_low_pct', 'change_high_pct']].round(1).to_string(index=False))
    print(f'saved {OUT / "9_sensitivity.png"}, .pdf and sensitivity.csv')


if __name__ == '__main__':
    main()
