"""
figures_studies.py - Figures of the height, kite L/D, and F_max studies
===================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt

from .. import wind as da
from .settings import (BASE, FMAX_CLASSES, FMAX_LIMIT, FMAX_VALUES,
                       HEIGHT_CLASSES, HEIGHT_STROKES, HEIGHT_ZBAR_LIMIT, HEIGHT_ZMIN, LD_CLASSES,
                       LD_VALUES)
from .cases import N_CLASSES, _key, ld_case, make_case
from .style import _style


# =====================================================================================
# FIGURES
# =====================================================================================
def _class_lines(ax, xs, rows_per_class):
    """
    One line per wind class (feasible points only). Returns the classes without any
    feasible point, so the figure can list them.
    """
    cmap = plt.get_cmap('viridis')
    none = []
    for cls, rows in rows_per_class:
        S = np.array([r['S'] if r['feasible'] else np.nan for r in rows])
        if np.all(np.isnan(S)):
            none.append(f'C{cls}')
            continue
        col = cmap(0.1 + 0.8 * (cls - 1) / max(1, N_CLASSES - 1))
        ax.plot(xs, S, 'o-', color=col, ms=4, label=da.CLASS_NAMES[cls - 1])
    return none


def fig_size_vs_height(res, df=None):
    """
    Study 2: kite area against the lowest flying height z_min, one line per stroke
    (z_max - z_min), one panel per class in HEIGHT_CLASSES (up to 5 per row, each with its own y-scale).
    The baseline is marked; missing points: no kite up to S_MAX reaches the target.
    """
    ncol = min(5, len(HEIGHT_CLASSES))
    nrow = -(-len(HEIGHT_CLASSES) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow + 0.6), squeeze=False)
    axs = axs.ravel()
    cols = ['#9ecae1', '#2b6cb0', '#08306b']
    for i, (ax, cls) in enumerate(zip(axs, HEIGHT_CLASSES)):
        for d, col in zip(HEIGHT_STROKES, cols):
            zs = [a for a in HEIGHT_ZMIN if a + d / 2 <= HEIGHT_ZBAR_LIMIT]
            rows = [res[_key(make_case(cls, zmin=a, zmax=a + d))] for a in zs]
            S = [r['S'] if r['feasible'] else np.nan for r in rows]
            ax.plot(zs, S, 'o-', color=col, label=f'stroke {d} m (z_max = z_min + {d} m)')
        base = res[_key(make_case(cls))]
        if base['feasible']:
            ax.plot(BASE['zmin'], base['S'], 's', color='#d97706', ms=8, zorder=3,
                    label=f"baseline {BASE['zmin']:.0f}-{BASE['zmax']:.0f} m")
        _style(ax, da.CLASS_NAMES[cls - 1],
               'lowest flying height z_min [m]' if i >= len(HEIGHT_CLASSES) - ncol else None,
               'kite area S [m²]' if i % ncol == 0 else None)
        ax.title.set_fontsize(10)
        ax.set_xticks(HEIGHT_ZMIN)
    for ax in axs[len(HEIGHT_CLASSES):]:
        ax.set_visible(False)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    return fig


def fig_size_vs_ld(res, df=None):
    """Study 3: kite area against the kite lift-to-drag ratio (sources in LD_VALUES), per class."""
    LDs = list(LD_VALUES)
    fig, ax = plt.subplots(figsize=(11, 5.8))
    _class_lines(ax, LDs, [(c, [res[_key(ld_case(c, LD))] for LD in LDs]) for c in LD_CLASSES])
    for LD in LDs:
        ax.axvline(LD, color='#eeeeee', lw=0.8, zorder=0)
    ax.set_xticks(LDs, [f'{LD:g}' for LD in LDs])
    ax.set_xlim(min(LDs) - 0.15, max(LDs) + 0.5)
    _style(ax, 'Kite area against kite lift-to-drag ratio', 'kite L/D (C_L,o = 0.9 fixed) [-]',
           'projected kite area S [m²]')
    ax.legend(frameon=False, fontsize=7.5, loc='upper left', bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    return fig


def fig_size_vs_fmax(res, df=None):
    """Study 4: kite area against the maximum tether force, one line per class (half a report
    page, 3.1 in wide; legend below with the wind-bin numbers B1-B10, ranges in the caption)."""
    F = np.array(FMAX_VALUES) / 1e3
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    _class_lines(ax, F, [(c, [res[_key(make_case(c, Fmax=f))] for f in FMAX_VALUES])
                         for c in FMAX_CLASSES])
    ax.set_xticks(F[::2] if len(F) > 8 else F)
    ax.set_xlim(F.min() - 2, F.max() + 2)
    ax.tick_params(labelsize=7)
    _style(ax, None, 'maximum tether force [kN]', 'projected kite area [m²]')
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, ['B' + lab.split(':')[0][1:] for lab in labels], frameon=False, fontsize=7, ncol=5,
              loc='upper center', bbox_to_anchor=(0.5, -0.24), handlelength=1.4, columnspacing=1.0,
              markerscale=0.8)
    fig.tight_layout()
    return fig
