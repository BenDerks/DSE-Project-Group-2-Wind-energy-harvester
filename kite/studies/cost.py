"""
cost.py - Cost of each sized kite system: CapEx, OpEx and LCoE (study 4b)
==========================================================================

Prices every case of the F_max study (FMAX_VALUES x FMAX_CLASSES) with the cost model of the
report (Concept Characteristics, kite: CapEx, OpEx, LCoE; Joshi 2025, Ch. 4), so the maximum
tether force can be chosen on cost: a higher F_max gives a smaller kite but a thicker tether, a
heavier drum and a higher rated power.

    python kite/run.py studies lifecost_vs_fmax cost_vs_fmax

OUTPUT (kite/outputs/results/)
    lifecost_vs_fmax.png  lifetime cost of kite + tether, both including their replacements over
                          the project lifetime, against F_max, one line per wind bin; the cheapest
                          F_max per bin is marked. Every design delivers the same 30 kW mean, so
                          the same energy: only the cost differs. OpEx (operations, site,
                          installation) is left out on purpose.
    cost_vs_fmax.png      LCoE against F_max (full report cost model, incl. OpEx)
    lifecost_vs_height.png  the same lifetime kite + tether cost for the height study: against
                          z_min, one line per stroke, one panel per wind bin (as size_vs_height);
                          + lifecost_vs_height.csv
    cost_vs_fmax.csv      every case: kite area, tether diameter, drum mass, rated power, flying
                          hours, replacements, CapEx per component, OpEx per item, lifetime kite
                          and tether cost, LCoE (written by either figure)

Replacements in the lifetime cost are the expected numbers (worn per year x lifetime), not
rounded down as in the report, so the curves are smooth.

SCOPE (as the report)
    Kite, tether and ground station up to the generator. The generator, power electronics,
    battery and solar panels are excluded, so a higher rated power is only charged through the
    operations cost (scales with P_rated), not through a larger generator.

All sizes come from the cached sizing results (runner.run_case): flat area A, tether diameter dt
and length rmax, tether mass mt_tot, rated power P_rated, loading factor LF (kite_life_yr) and
the cycle power per wind bin (for the hours out of operation). Nothing is sized again here.
"""

from math import pi

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .. import wind as da
from .settings import (BASE, FMAX_CLASSES, FMAX_VALUES, HEIGHT_CLASSES, HEIGHT_STROKES,
                       HEIGHT_ZBAR_LIMIT, HEIGHT_ZMIN, RESULT_DIR)
from .cases import N_CLASSES, _key, make_case
from .style import _style

# ---- Cost model inputs (report, Concept Characteristics, kite) -------------------------
COST = dict(
    p_fabric=45.0,        # [EUR/m2] kite fabric per m2 flat area             Joshi 2025
    p_bridle=8.0,         # [EUR/m2] bridle per m2 flat area                  Joshi 2025
    C_avio=30e3,          # [EUR]    avionics, early-series soft wing         Joshi 2025
    p_t=80.0,             # [EUR/kg] tether                                   Joshi 2025
    p_st=7.0,             # [EUR/kg] steel (drum)                             Joshi 2025
    rho_st=7850.0,        # [kg/m3]  steel density
    sigma_t_break=1.5e9,  # [Pa]     tether breaking strength (drum wall)     Joshi 2025
    sigma_st=5e8,         # [Pa]     steel strength (drum wall)               Joshi 2025
    drum_ratio=100.0,     # [-]      drum diameter / tether diameter          Joshi 2025
    f_l=1.1,              # [-]      safety factor on tether length (drum)    Joshi 2025
    f_d=1.1,              # [-]      safety factor on winding pitch (drum)    Joshi 2025
    yaw_equals_drum=True,  # yaw system + winding mechanism priced as one drum (report assumption)
    C_mast=1440.0,        # [EUR]    launch mast, 10 m F34 truss              Global Truss price
    C_container=2250.0,   # [EUR]    20 ft container as foundation            Swift Containers
    p_ops=60.0,           # [EUR/kW/yr] operations                             Joshi 2025
    p_site=40.0,          # [EUR/kW/yr] site preparation (every deployment)    Joshi 2025
    p_inst=40.0,          # [EUR/kW/yr] installation; decommissioning = 0.5x   Joshi 2025
    L_tether_h=1000.0,    # [h]      tether replacement interval              A. Luca (2026)
    f_dep=0.5,            # [-]      deployed fraction of the year (6 of 12 months)
    deployment_h=4380.0,  # [h]      one six-month deployment
    r=0.07,               # [-]      discount rate                            OpenEI / DOE LCOE
    N_y=15,               # [yr]     project lifetime
)


def annuity(r=COST['r'], N=COST['N_y']):
    """Annuity factor a = sum 1/(1+r)^y over y = 1..N (9.11 for 7 %, 15 years)."""
    return sum(1 / (1 + r) ** y for y in range(1, N + 1))


def drum_mass(dt, l_t, c=COST):
    """Steel drum mass [kg] for tether diameter dt [m] and length l_t [m] (report Eqs. D.7, D.10)."""
    d = c['drum_ratio'] * dt
    t = 2 * pi * c['sigma_t_break'] / (4 * c['sigma_st']) * dt
    L = c['f_l'] * l_t / (pi * d) * c['f_d'] * dt
    return c['rho_st'] * pi * t * (d - t) * L


def case_cost(r, c=COST):
    """
    CapEx, OpEx and LCoE of one sized case (a run_case summary). Returns a dict, or None if the
    case is not feasible. AEP is the target mean power over the deployed hours, as in the report.
    """
    if not r['feasible']:
        return None
    P_target = r['case']['P_target']                          # [W]
    A, mt, dt, l_t = r['A'], r['mt_tot'], r['dt'], r['rmax']

    # CapEx [EUR]
    C_kstr = (c['p_fabric'] + c['p_bridle']) * A
    C_kite = C_kstr + c['C_avio']
    C_t = c['p_t'] * mt
    m_drum = drum_mass(dt, l_t, c)
    C_drum = c['p_st'] * m_drum
    C_yaw = C_drum if c['yaw_equals_drum'] else 0.0
    capex = C_kite + C_t + C_drum + C_yaw + c['C_mast'] + c['C_container']

    # Hours out of operation per deployment: wind bins where the kite makes no power
    pj, Pc = np.array(r['pj']), np.array(r['Pc'])
    t_out = c['deployment_h'] * float(pj[~(Pc > 0)].sum())
    t_fly = c['deployment_h'] - t_out                         # [h/yr], one deployment a year

    # OpEx [EUR/yr]
    P_rated_kW = r['P_rated'] / 1e3
    C_ops = (c['p_ops'] + c['p_site'] + 1.5 * c['p_inst']) * P_rated_kW
    f_k = c['f_dep'] / r['kite_life_yr']                      # kites worn per year
    f_t = t_fly / c['L_tether_h']                             # tethers worn per year
    opex = C_ops + f_k * C_kstr + f_t * C_t

    # Lifetime cost of kite and tether incl. replacements (no OpEx, no discounting)
    n_k, n_t = f_k * c['N_y'], f_t * c['N_y']                 # expected structures / tethers worn
    life_kite = C_kstr * (1 + n_k)                            # avionics are not replaced
    life_tether = C_t * (1 + n_t)

    a = annuity(c['r'], c['N_y'])
    aep = P_target / 1e3 * 8760 * c['f_dep']                  # [kWh/yr]
    lcoe = (capex + a * opex) / (a * aep)
    return dict(cls=r['case']['cls'], Fmax_kN=r['case']['Fmax'] / 1e3, S_m2=r['S'], A_m2=A,
                dt_mm=dt * 1e3, tether_kg=mt, drum_kg=m_drum, P_rated_kW=P_rated_kW,
                t_out_h=t_out, t_fly_h=t_fly, LF=r['LF'], n_kite=n_k, n_tether=n_t,
                capex_kite=C_kite, capex_tether=C_t, capex_drum=C_drum, capex_yaw=C_yaw,
                capex_other=c['C_mast'] + c['C_container'], capex=capex,
                opex_ops=C_ops, opex_kite=f_k * C_kstr, opex_tether=f_t * C_t, opex=opex,
                life_kite=life_kite, life_tether=life_tether,
                life_kite_tether=life_kite + life_tether,
                aep_kWh=aep, lcoe=lcoe)


def cost_table(res):
    """Cost of every F_max case that is feasible (one row each)."""
    rows = []
    for cls in FMAX_CLASSES:
        for F in FMAX_VALUES:
            out = case_cost(res[_key(make_case(cls, Fmax=F))])
            if out is not None:
                rows.append(out)
    return pd.DataFrame(rows)


def _fig_vs_fmax(res, col_name, ylabel, scale=1.0):
    """
    One quantity of cost_table against the maximum tether force, one line per wind bin (half a
    report page, 3.1 in wide, as size_vs_fmax); an open circle marks the cheapest F_max of each
    bin. Also writes cost_vs_fmax.csv.
    """
    t = cost_table(res)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(RESULT_DIR / 'cost_vs_fmax.csv', index=False)

    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    for cls, g in t.groupby('cls'):
        col = cmap(0.1 + 0.8 * (cls - 1) / max(1, N_CLASSES - 1))
        ax.plot(g['Fmax_kN'], g[col_name] / scale, 'o-', color=col, ms=3, lw=1.0, label=f'B{cls}')
        best = g.loc[g[col_name].idxmin()]
        ax.plot(best['Fmax_kN'], best[col_name] / scale, 'o', ms=7, mfc='none', mec='black',
                mew=0.8)
    F = np.array(FMAX_VALUES) / 1e3
    ax.set_xticks(F[::2] if len(F) > 8 else F)
    ax.set_xlim(F.min() - 2, F.max() + 2)
    ax.tick_params(labelsize=7)
    _style(ax, None, 'maximum tether force [kN]', ylabel)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc='upper center', bbox_to_anchor=(0.5, -0.24),
              handlelength=1.4, columnspacing=1.0, markerscale=0.8)
    fig.tight_layout()
    return fig


def fig_cost_vs_fmax(res, df=None):
    """LCoE against F_max (full report cost model, incl. OpEx)."""
    return _fig_vs_fmax(res, 'lcoe', 'LCoE [EUR/kWh]')


def fig_lifecost_vs_fmax(res, df=None):
    """Lifetime cost of kite + tether incl. replacements against F_max (no OpEx)."""
    return _fig_vs_fmax(res, 'life_kite_tether', 'kite + tether, lifetime [kEUR]', scale=1e3)


def fig_lifecost_vs_height(res, df=None):
    """
    Lifetime cost of kite + tether incl. replacements for the height study (no OpEx): against the
    lowest flying height z_min, one line per stroke, one panel per wind bin, laid out as
    size_vs_height. A higher window gives a smaller kite but a longer (2.4 x z_max) tether, which
    is replaced 40-60 times. Also writes lifecost_vs_height.csv.
    """
    rows = []
    for cls in HEIGHT_CLASSES:
        for d in HEIGHT_STROKES:
            for a in HEIGHT_ZMIN:
                if a + d / 2 > HEIGHT_ZBAR_LIMIT:
                    continue
                out = case_cost(res[_key(make_case(cls, zmin=a, zmax=a + d))])
                if out is not None:
                    rows.append(dict(out, zmin=a, zmax=a + d, stroke=d))
    t = pd.DataFrame(rows)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    t.round(4).to_csv(RESULT_DIR / 'lifecost_vs_height.csv', index=False)

    ncol = min(5, len(HEIGHT_CLASSES))
    nrow = -(-len(HEIGHT_CLASSES) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow + 0.6), squeeze=False)
    axs = axs.ravel()
    cols = ['#9ecae1', '#2b6cb0', '#08306b']
    for i, (ax, cls) in enumerate(zip(axs, HEIGHT_CLASSES)):
        g = t[t['cls'] == cls] if len(t) else t
        for d, col in zip(HEIGHT_STROKES, cols):
            gd = g[g['stroke'] == d] if len(g) else g
            ax.plot(gd['zmin'] if len(gd) else [], gd['life_kite_tether'] / 1e3 if len(gd) else [],
                    'o-', color=col, label=f'stroke {d} m (z_max = z_min + {d} m)')
        base = case_cost(res[_key(make_case(cls))])
        if base is not None:
            ax.plot(BASE['zmin'], base['life_kite_tether'] / 1e3, 's', color='#d97706', ms=8,
                    zorder=3, label=f"baseline {BASE['zmin']:.0f}-{BASE['zmax']:.0f} m")
        _style(ax, da.CLASS_NAMES[cls - 1].replace('C', 'B', 1),
               'lowest flying height z_min [m]' if i >= len(HEIGHT_CLASSES) - ncol else None,
               'kite + tether, lifetime [kEUR]' if i % ncol == 0 else None)
        ax.title.set_fontsize(10)
        ax.set_xticks(HEIGHT_ZMIN)
    for ax in axs[len(HEIGHT_CLASSES):]:
        ax.set_visible(False)
    # legend from the panel with the most entries (a bin without a feasible baseline has fewer)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axs), key=lambda hl: len(hl[1]))
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    return fig
