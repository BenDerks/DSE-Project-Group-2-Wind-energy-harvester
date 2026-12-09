"""
plots.py - Figures of the kite validation: the kite model against its references
=================================================================================

Recomputes every comparison of verification/kite/subsystem (same set-ups and inputs as the
tests) with the CURRENT kite code and data, and saves the figures to verification/kite/outputs/.

    python verification/kite/plots.py

FIGURES
    0_overview.png                 every comparison as % deviation, with the test's acceptance band
    1_three_regime.png             S1  power curves: massless three-regime reference, kite model, Loyd
    2_vdv2019.png                  S2  phase powers and cycle time of two measured cycles
    3_falcon.png                   S3  Kitepower Falcon brochure curve vs kite model (two wind heights)
    4_skysails.png                 S4  SkySails PN-14 measured (windtest) curve vs kite model
    5_awespa.png                   S5  AWESPA vs kite model: (a) reel-out and reel-in force,
                                       (b) reel-out, reel-in and cycle power
    7_products_falcon_skysails.png S3 + S4 in one graph
    7_products_half.png/.pdf       the same, compact for half the text width (3.1 in), to place
                                   next to 9_sensitivity_half in the report (reference heights
                                   go in the caption)
    8_falcon_reel_in_sensitivity.png  S3  Falcon cycle power at rated wind against the reel-in
                                       depower (sensitivity, not a test)
    9_sensitivity.png/.pdf         kite area of the selected design against the model parameters
                                       (made by sensitivity.py, not by this script)

The test bands in the overview are the ones in the subsystem tests; keep them equal when a
test changes. Run time: about a minute with numba.
"""

import sys
from math import cos, pi, radians, sin
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                                     # kite package

import matplotlib                                                 # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import Rectangle                          # noqa: E402

from kite import model as km                                      # noqa: E402
from verification.kite.subsystem import three_regime as tr        # noqa: E402
from verification.kite.subsystem import vdv2019 as vdv            # noqa: E402
from verification.kite.subsystem.references import (ETA, FALCON, SKYSAILS, V_GRID,  # noqa: E402
                                                    falcon_curve, falcon_model, model_curve,
                                                    rayleigh, skysails_model)

OUT = Path(__file__).resolve().parent / 'outputs'
DATA = Path(__file__).resolve().parent / 'subsystem' / 'data'


# =====================================================================================
# COMPUTE (same set-ups as the subsystem tests)
# =====================================================================================
def compute():
    """All comparisons as one dict of arrays (see the test files for the set-ups)."""
    r = {}
    beta = km.P['beta_o']

    # S1 three-regime reference (test_three_regime.py)
    p = dict(km.P, P_gen_max=20e3)
    S, F, rmin, rmax = 19.75, 5000.0, 200.0, 385.0
    zmin, zmax = rmin * sin(radians(beta)), rmax * sin(radians(beta))
    geo = km.geometry(zmin, zmax, F, p)
    ref = tr.power_curve(V_GRID, geo['rho'], S, p['CLo'], p['CDko'], p['CLi'], p['CDki'], p['CDc'],
                         geo['dt'], rmin, rmax, beta, F, 20e3, p['vmax'], p['vmax'])
    matched = model_curve(V_GRID, S, 1e-6, zmin, zmax, F,
                          dict(p, phi_o=0.0, chi_o=90.0, amax=1e9, rho_t=1e-9, transition_energy=False))
    full = model_curve(V_GRID, S, 22.8, zmin, zmax, F, p)
    E2 = (p['CLo'] / p['CDko'])**2
    loyd = 4 / 27 * 0.5 * geo['rho'] * V_GRID**3 * S * p['CLo'] * np.sqrt(1 + 1 / E2) * (1 + E2) \
        * cos(radians(beta))**3
    r['S1'] = dict(v=V_GRID, ref=np.asarray(ref['P_c']), ref_F=np.asarray(ref['F_o']),
                   ref_Po=np.asarray(ref['P_o']), Fmax=F, P_gen=20e3, matched=matched, full=full, loyd=loyd)

    # S2 van der Vlugt et al. 2019 (test_vdv2019.py)
    r['S2'] = {n: dict(published=vdv.PUBLISHED[n], as_used=vdv.kite_model_as_used(n),
                       replica=vdv.replica(n)) for n in vdv.CASES}

    # S3 Kitepower Falcon (test_products.py): wind height of the brochure unknown, two readings
    flight, ground = falcon_model(V_GRID), falcon_model(V_GRID, FALCON['z_ref'])
    vv = np.arange(0.25, 30, 0.5)
    r['S3'] = dict(v=V_GRID, model=ground, model_flight=flight, published=falcon_curve(V_GRID),
                   z_ref=FALCON['z_ref'],
                   means={m: dict(published=float(np.sum(rayleigh(m, vv) * falcon_curve(vv))),
                                  model=float(np.sum(rayleigh(m, V_GRID) * ground))) for m in (5, 7, 9)})
    # Sensitivity: cycle power at rated wind (16 m/s at the kite) against the reel-in lift
    # coefficient, for two reel-in speed limits; the brochure cycle for comparison
    cli = np.array([0.20, 0.175, 0.15, 0.125, 0.10])
    r['S3']['sens'] = dict(v_kite=16.0, CLi=cli, CLi_model=km.P['CLi'], CDki=km.P['CDki'],
                           P={vm: np.array([falcon_model([16.0], p_over=dict(CLi=c, vmax=vm))[0] for c in cli])
                              for vm in (10.0, 20.0)},
                           P_brochure=FALCON['reel_out_share'] * FALCON['P_reel_out_el']
                           - (1 - FALCON['reel_out_share']) * FALCON['P_reel_in_el'])

    # S4 SkySails PN-14 (test_products.py): measured windtest curve, electrical
    w = pd.read_csv(DATA / 'skysails_pn14_windtest.csv')
    meas = w[w['kind'] == 'measured']
    r['S4'] = dict(v=V_GRID, model=skysails_model(V_GRID, eta=ETA), windtest=w,
                   v_meas=meas['v_ref_m_s'].to_numpy(), P_meas=meas['P_cycle_kW'].to_numpy() * 1e3,
                   model_at_meas=skysails_model(meas['v_ref_m_s'].to_numpy(), eta=ETA),
                   F_max=SKYSAILS['F_max'])

    # S5 AWESPA (test_awespa.py)
    a = pd.read_csv(DATA / 'awespa_v3_25_qsm.csv')
    a = a[(a['profile'] == 4) & (a['successful'] == 1)].reset_index(drop=True)
    p = dict(km.P, CLo=0.63, CDko=0.14, CLi=0.4, CDki=0.12, CDc=1.1, rho_t=724.0, beta_o=30.0,
             phi_o=11.5, chi_o=93.0, Fi_min=750.0, vmax=10.0, P_gen_max=40e3, w=19.0 / 19.75)
    g = km.geometry(160 * sin(radians(30)), 475 * sin(radians(30)), 8200.0, p)
    g.update(dt=0.006, mt=pi / 4 * 0.006**2 * 724.0 * g['rbar'])
    shape = np.interp(g['zbar'], [150, 200, 240], [a['shape_150'][0], 1.0, a['shape_240'][0]])
    ops = [km.operating_point(v * shape, 19.75, g, 8200.0, p) for v in a['v_200m']]
    get = lambda key: np.array([o[key] if isinstance(o, dict) else np.nan for o in ops])  # noqa: E731
    r['S5'] = dict(v=a['v_200m'].to_numpy(), P_ref=a['P_cycle_W'].to_numpy(),
                   Po_ref=a['P_out_W'].to_numpy(), F_ref=a['F_out_N'].to_numpy(),
                   Fi_ref=a['F_in_N'].to_numpy(), ti_ref=a['t_in_s'].to_numpy(),
                   Pi_ref=np.abs(a['P_in_W'].to_numpy()),   # AWESPA reports reel-in power negative
                   P_model=np.nan_to_num(get('Pc')), Po_model=get('Po'), F_model=np.nan_to_num(get('Fo')),
                   Fi_model=get('Fi_mean'), ti_model=get('ti'), Pi_model=get('Pi'))
    return r


# =====================================================================================
# STYLE
# =====================================================================================
TXT, TXT2, GRID, BAND = '#191919', '#666666', '#e8e8e8', '#eef1f5'
C = ['#257de0', '#f47230', '#00b894', '#f2a600']             # categorical slots 1-4
GOOD, KNOWN_GAP, FAIL = '#0aac23', '#f18a59', '#dc3c3d'       # status colours (with a label)
plt.rcParams.update({'font.size': 10, 'text.color': TXT, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.edgecolor': '#bbbbbb',
                     'axes.titleweight': 'bold', 'axes.titlesize': 11, 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
                     'lines.linewidth': 2})


def _style(ax, ygrid=True):
    ax.spines[['top', 'right']].set_visible(False)
    if ygrid:
        ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _end_label(ax, x, y, text, color, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords='offset points', va='center', fontsize=9)
    ax.plot([x], [y], 'o', ms=5, color=color, mec='white', mew=1.5, zorder=5)


def _note(fig, text, y=-0.04):
    fig.text(0.0, y, text, fontsize=8, color=TXT2)


def _pct(model, ref):
    return 100 * (np.asarray(model, float) / np.asarray(ref, float) - 1)


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print('saved', OUT / name)


# =====================================================================================
# FIGURES
# =====================================================================================
def fig_overview(r):
    """Every comparison of the subsystem tests as % deviation, with the test band."""
    rows = []                                    # (test, label, values [%], band lo, band hi)
    v1 = r['S1']['v']
    for v in (8, 12, 16):
        i = int(np.argmin(abs(v1 - v)))
        rows.append(('S1', f'Three-regime ref. (upper bound), {v} m/s',
                     [_pct(r['S1']['full'][i], r['S1']['ref'][i])], -50, 2))
    for n in ('moderate', 'strong'):
        s = r['S2'][n]
        for src, tol, name in (('experiment', 20, 'measured'), ('model', 15, 'published model')):
            for run, rn in (('as_used', 'as used'), ('replica', 'replica')):
                rows.append(('S2', f'vdV 2019 {n}: P_c vs {name} ({rn})',
                             [_pct(s[run]['P_c'], s['published'][src]['P_c'])], -tol, tol))
    for m, x in r['S3']['means'].items():
        rows.append(('S3', f'Falcon mean power, Rayleigh {m} m/s (wind read at 10 m)',
                     [_pct(x['model'], x['published'])], -25, 25))
    s4 = r['S4']
    for lab, c in (('below 12 m/s', s4['v_meas'] < 12), ('12-15.3 m/s (force limit)', s4['v_meas'] >= 12)):
        rows.append(('S4', f'SkySails PN-14 measured curve, {lab}',
                     list(_pct(s4['model_at_meas'][c], s4['P_meas'][c])), -25, 25))
    s5, v5 = r['S5'], r['S5']['v']
    below, above, flies = (v5 >= 7) & (v5 <= 13), (v5 >= 14) & (v5 <= 25), (v5 >= 7) & (v5 <= 25)
    rows.append(('S5', 'AWESPA power, 7-13 m/s', list(_pct(s5['P_model'][below], s5['P_ref'][below])), -10, 10))
    rows.append(('S5', 'AWESPA power, 14-25 m/s', list(_pct(s5['P_model'][above], s5['P_ref'][above])), -25, 2))
    rows.append(('S5', 'AWESPA reel-out force, 7-25 m/s', list(_pct(s5['F_model'][flies], s5['F_ref'][flies])), -15, 15))
    rows.append(('S5', 'AWESPA reel-in force, 7-25 m/s', list(_pct(s5['Fi_model'][flies], s5['Fi_ref'][flies])), -20, 20))

    known = {'S3'}                               # Rayleigh 9 m/s marked xfail in test_products.py
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(rows) + 1.4))
    labels = []
    for k, (sid, lab, vals, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - k
        ok = all(lo <= v <= hi for v in vals)
        status, col = ('PASS', GOOD) if ok else (('KNOWN GAP', KNOWN_GAP) if sid in known else ('FAIL', FAIL))
        ax.add_patch(Rectangle((lo, y - 0.32), hi - lo, 0.64, color=BAND, lw=0, zorder=1))
        ax.plot(vals, [y] * len(vals), 'o', ms=7, color=col, mec='white', mew=1.2, zorder=3)
        if len(vals) > 1:
            ax.plot([min(vals), max(vals)], [y, y], color=col, lw=1.2, zorder=2)
        mark = {'PASS': '✓', 'FAIL': '✗'}.get(status, '!')
        ax.text(33, y, f'{mark} {status}   {max(vals, key=abs):+.1f}%', va='center', fontsize=9)
        labels.append(f'{sid}  {lab}')
    for s in range(1, len(rows)):
        if rows[s][0] != rows[s - 1][0]:
            ax.axhline(len(rows) - s - 0.5, color=GRID, lw=1)
    ax.set_yticks(range(len(rows))[::-1], labels, fontsize=9)
    ax.tick_params(axis='y', length=0)
    ax.axvline(0, color='#999999', lw=1)
    ax.set_xlim(-70, 30)
    ax.set_xlabel('kite model vs reference [%]   (shaded: acceptance band of the test)')
    n_pass = sum(all(lo <= v <= hi for v in vals) for _, _, vals, lo, hi in rows)
    ax.set_title(f'Kite model against its references: {n_pass} of {len(rows)} comparisons inside their band')
    _style(ax, ygrid=False)
    ax.grid(axis='x', color=GRID, lw=0.8)
    _note(fig, 'S1 checks that the model stays below the idealised massless reference (-50% to +2%). '
               'Worst point per row on the right. ✓ pass, ✗ fail, ! known gap (xfail).', y=-0.02)
    _save(fig, '0_overview.png')


def fig_three_regime(r):
    """
    S1 power curves. Red: beyond Loyd's ideal crosswind power. Orange: below Loyd but above the
    reference, so not reachable with this tether-force and generator limit.
    """
    s = r['S1']
    red, orange = '#ec4647', '#f47230'
    fig, ax = plt.subplots(figsize=(9, 4.6))
    top = s['ref'].max() / 1e3 * 1.35
    v_fine = np.linspace(0.0, 26.0, 600)
    loyd = s['loyd'][-1] / s['v'][-1]**3 * v_fine**3 / 1e3        # Loyd's power grows with v^3
    ref = np.interp(v_fine, np.r_[0.0, s['v']], np.r_[0.0, s['ref']]) / 1e3
    ref[v_fine > s['v'][-1]] = np.nan
    ax.fill_between(v_fine, np.minimum(loyd, top), top, color=red, alpha=0.10, lw=0, zorder=0)
    ax.fill_between(v_fine, ref, np.minimum(loyd, top), where=loyd > ref, color=orange, alpha=0.14,
                    lw=0, zorder=0)
    dash = (0, (5, 2.5))
    ax.plot(s['v'], s['ref'] / 1e3, color=orange, ls=dash, label='three-regime reference (massless, idealised)')
    for key, lab, col in [('matched', 'kite model, matched to reference (massless)', C[0]),
                          ('full', 'kite model, full (mass, transition)', C[2])]:
        ax.plot(s['v'], s[key] / 1e3, color=col, label=lab)
    ax.plot(v_fine, loyd, color=red, lw=1.6, ls=dash, label="Loyd's ideal crosswind power (shaded: not reachable)")
    ax.set_ylim(0, top)
    ax.set_xlim(0, 26)
    ax.set_xlabel('wind speed [m/s]')
    ax.set_ylabel('cycle power [kW]')
    ax.legend(loc='lower center', bbox_to_anchor=(0.62, 0.02), fontsize=8.5)
    _style(ax)
    _save(fig, '1_three_regime.png')


def fig_vdv2019(r):
    quantities = [('P_c', 'cycle power [kW]'), ('P_o', 'reel-out power [kW]'),
                  ('P_i', 'reel-in power [kW]'), ('t_c', 'cycle time [s]')]
    sources = [('measured', C[0]), ('published model', C[1]), ('kite model as used', C[2]),
               ('kite model, paper set-up', C[3])]
    fig, axs = plt.subplots(2, 4, figsize=(13, 6))
    for row, n in enumerate(('moderate', 'strong')):
        s = r['S2'][n]
        for col, (q, lab) in enumerate(quantities):
            ax = axs[row, col]
            y = [s['published']['experiment'][q], s['published']['model'][q], s['as_used'][q], s['replica'][q]]
            ax.bar(range(4), y, width=0.7, color=[c for _, c in sources], edgecolor='white', linewidth=2)
            for i, val in enumerate(y):
                ax.text(i, val, f'{val:.1f}' if q != 't_c' else f'{val:.0f}', ha='center',
                        va='bottom' if val >= 0 else 'top', fontsize=8)
            ax.axhline(0, color='#999999', lw=0.8)
            ax.set_xticks([])
            ax.set_title(f'{n} wind: {lab}', fontsize=9.5)
            lo, hi = min(0, min(y)), max(0, max(y))
            ax.set_ylim(lo * 1.25, hi * 1.2 if hi > 0 else 0.5)
            _style(ax)
    fig.legend([Rectangle((0, 0), 1, 1, color=c) for _, c in sources], [s for s, _ in sources],
               loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('S2  Two measured pumping cycles (van der Vlugt et al. 2019): measurement, published model '
                 'and kite model', x=0.0, ha='left', fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, '2_vdv2019.png')


def fig_falcon(r):
    s = r['S3']
    past = (s['model'] <= 0) & (s['v'] > 10)                       # past the model's cut-out
    ground = np.where(past, np.nan, s['model'])
    cut = f"; cut-out at {s['v'][past][0]:.1f} m/s" if past.any() else ''
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.fill_between(s['v'], s['model_flight'] / 1e3, ground / 1e3, color=C[1], alpha=0.12, lw=0,
                    label='kite model between the two wind-height readings')
    ax.plot(s['v'], s['published'] / 1e3, color=C[0], label='Kitepower Falcon brochure')
    ax.plot(s['v'], ground / 1e3, color=C[1],
            label=f"kite model, brochure wind read at {s['z_ref']:.0f} m (log profile{cut})")
    ax.plot(s['v'], s['model_flight'] / 1e3, color=C[1], ls=(0, (4, 2)),
            label='kite model, brochure wind at flight height')
    ax.set_xlim(0, 26)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('wind speed on the brochure curve (height not stated) [m/s]')
    ax.set_ylabel('electrical cycle power [kW]')
    ax.legend(loc='upper left', fontsize=9)
    _style(ax)
    _save(fig, '3_falcon.png')


def fig_falcon_reel_in(r):
    """Sensitivity: how much better the reel-in depower would have to be to reach the brochure cycle."""
    s = r['S3']['sens']
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhline(s['P_brochure'] / 1e3, color=C[0], lw=1.6)
    ax.annotate('brochure cycle: 130 kW for 80 %, -20 kW for 20 %', (s['CLi'][-1], s['P_brochure'] / 1e3),
                xytext=(0, -12), textcoords='offset points', ha='right', fontsize=8, color=TXT2)
    for (vm, P), col, ls in zip(s['P'].items(), (C[1], C[1]), ('-', (0, (4, 2)))):
        ax.plot(s['CLi'], P / 1e3, color=col, ls=ls, marker='o', ms=4,
                label=f'kite model, reel-in speed limit {vm:.0f} m/s')
    i = int(np.argmin(abs(s['CLi'] - s['CLi_model'])))
    ax.annotate('model value (TU Delft\n25 m$^2$ research kite)', (s['CLi'][i], s['P'][10.0][i] / 1e3),
                xytext=(8, -18), textcoords='offset points', fontsize=8, color=TXT2)
    ax.set_xlim(s['CLi'].max() + 0.01, s['CLi'].min() - 0.01)                 # more depower to the right
    ax.set_ylim(0, s['P_brochure'] / 1e3 * 1.15)
    ax.set_xlabel(f"reel-in lift coefficient $C_{{L,i}}$ ($C_{{D,i}}$ = {s['CDki']:.2f}), more depower to the right",
                  fontsize=9)
    ax.set_ylabel(f"cycle power at {s['v_kite']:.0f} m/s [kW el]", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc='lower right', fontsize=8)
    _style(ax)
    _save(fig, '8_falcon_reel_in_sensitivity.png')


def fig_skysails(r):
    s, w = r['S4'], r['S4']['windtest']
    meas, calc = w[w['kind'] == 'measured'], w[w['kind'] == 'calculated']
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(calc['v_ref_m_s'], calc['P_cycle_kW'], color=C[0], label="SkySails' own model curve")
    ax.plot(meas['v_ref_m_s'], meas['P_cycle_kW'], 'o', ms=6, color=C[0], mec='white', mew=1.2,
            label='SkySails measured (windtest, IEC 61400-12-1)')
    ax.plot(s['v'], s['model'] / 1e3, color=C[1],
            label=f"kite model, PN-14 inputs, F_max {s['F_max'] / 1e3:.0f} kN (electrical)")
    ax.set_xlim(0, 26)
    ax.set_ylim(0, max(s['model'].max() / 1e3, 130) * 1.1)
    ax.set_xlabel('wind speed at 200 m [m/s]')
    ax.set_ylabel('cycle power, electrical [kW]')
    ax.legend(loc='upper left', fontsize=9)
    _style(ax)
    _save(fig, '4_skysails.png')


def fig_awespa(r):
    """S5 in two panels: (a) reel-out and reel-in tether force, (b) reel-out, reel-in and cycle power.
    Colour = phase, line style = source (solid AWESPA, dashed kite model)."""
    s = r['S5']
    out, inn, cyc = C[0], C[1], TXT                         # phase colours (same in both panels)
    fig, (ax_f, ax_p) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    panels = [(ax_f, 'a', 'tether force [kN]', 'Tether force',
               [('F_ref', 'F_model', out, 'reel-out'), ('Fi_ref', 'Fi_model', inn, 'reel-in')]),
              (ax_p, 'b', 'power [kW]', 'Power',
               [('Po_ref', 'Po_model', out, 'reel-out'), ('Pi_ref', 'Pi_model', inn, 'reel-in (drawn)'),
                ('P_ref', 'P_model', cyc, 'cycle')])]
    flies = np.isfinite(s['Po_model'])                     # kite model below cut-in: no line
    for ax, letter, ylab, title, lines in panels:
        for kr, kmod, col, name in lines:
            ax.plot(s['v'], s[kr] / 1e3, color=col, lw=1.6)
            ax.plot(s['v'][flies], s[kmod][flies] / 1e3, color=col, lw=1.6, ls=(0, (4, 2)))
            y_end = np.nanmean([s[kr][-1], s[kmod][-1]]) / 1e3
            ax.annotate(name, (s['v'][-1], y_end), xytext=(4, 0), textcoords='offset points',
                        va='center', fontsize=8, color=col)
        ax.set_xlim(4, 25)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('wind speed at 200 m [m/s]', fontsize=9)
        ax.set_ylabel(ylab, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_title(f'{letter}   {title}', fontsize=10, fontweight='normal')
        _style(ax)
    ax_f.plot([], [], color=TXT2, lw=1.6, label='AWESPA (inertia-free QSM)')
    ax_f.plot([], [], color=TXT2, lw=1.6, ls=(0, (4, 2)), label='kite model')
    fig.tight_layout(w_pad=3.0, rect=(0, 0, 1, 0.93))
    fig.legend(loc='upper right', ncol=2, fontsize=8, handlelength=2.4, bbox_to_anchor=(1.0, 1.0))
    _save(fig, '5_awespa.png')


def fig_products(r):
    """The two company curves against the kite model with the inputs of references.py."""
    s3, s4, w = r['S3'], r['S4'], r['S4']['windtest']
    meas = w[w['kind'] == 'measured']
    fal = np.where((s3['model'] <= 0) & (s3['v'] > 10), np.nan, s3['model'])   # past cut-out: no line
    k = int(np.flatnonzero(np.isfinite(fal))[-1])
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot(s3['v'], s3['published'] / 1e3, color=C[0], lw=1.8,
            label='Kitepower Falcon, brochure curve (100 m$^2$ kite)')
    ax.plot(s3['v'], fal / 1e3, color=C[0], lw=1.8, ls=(0, (4, 2)), label='kite model, Falcon inputs')
    ax.plot(meas['v_ref_m_s'], meas['P_cycle_kW'], 'o', ms=5, color=C[1], mec='white', mew=1.0,
            label='SkySails PN-14, measured (Windtest)')
    ax.plot(s4['v'], s4['model'] / 1e3, color=C[1], lw=1.8, ls=(0, (4, 2)), label='kite model, PN-14 inputs')
    ax.plot([s3['v'][k]], [fal[k] / 1e3], 'x', ms=6, color=C[0], mew=1.5)
    ax.annotate('model cut-out', (s3['v'][k], fal[k] / 1e3), xytext=(0, -14), textcoords='offset points',
                ha='center', fontsize=8, color=TXT2)
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 150)
    ax.set_xlabel(f"wind speed [m/s]   (Falcon: at {s3['z_ref']:.0f} m, assumed; PN-14: at 200 m)", fontsize=9)
    ax.set_ylabel('electrical cycle power [kW]', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(loc='lower right', fontsize=8)
    _style(ax)
    _save(fig, '7_products_falcon_skysails.png')


def fig_products_half(r):
    """
    Compact version of fig_products() for half the text width (3.1 in x 2.9 in), to place next
    to 9_sensitivity_half. Shorter legend labels; the reference heights of the wind speed go
    in the caption. Saved as png and pdf.
    """
    s3, s4, w = r['S3'], r['S4'], r['S4']['windtest']
    meas = w[w['kind'] == 'measured']
    fal = np.where((s3['model'] <= 0) & (s3['v'] > 10), np.nan, s3['model'])   # past cut-out: no line
    k = int(np.flatnonzero(np.isfinite(fal))[-1])
    fig, ax = plt.subplots(figsize=(3.1, 2.9))
    ax.plot(s3['v'], s3['published'] / 1e3, color=C[0], lw=1.4, label='Falcon, brochure')
    ax.plot(s3['v'], fal / 1e3, color=C[0], lw=1.4, ls=(0, (4, 2)), label='model, Falcon inputs')
    ax.plot(meas['v_ref_m_s'], meas['P_cycle_kW'], 'o', ms=3.5, color=C[1], mec='white', mew=0.7,
            label='PN-14, measured')
    ax.plot(s4['v'], s4['model'] / 1e3, color=C[1], lw=1.4, ls=(0, (4, 2)), label='model, PN-14 inputs')
    ax.plot([s3['v'][k]], [fal[k] / 1e3], 'x', ms=4.5, color=C[0], mew=1.2)
    ax.annotate('model cut-out', (s3['v'][k], fal[k] / 1e3), xytext=(0, -10), textcoords='offset points',
                ha='center', fontsize=7, color=TXT2)
    ax.set_xlim(0, 26)
    ax.set_ylim(0, 150)
    ax.set_xlabel('wind speed [m/s]', fontsize=8)
    ax.set_ylabel('electrical cycle power [kW]', fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(loc='lower right', fontsize=7, handlelength=2.2)
    _style(ax)
    fig.tight_layout(pad=0.2)
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'7_products_half.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved', OUT / '7_products_half.png', 'and .pdf')


def main():
    r = compute()
    for f in (fig_overview, fig_three_regime, fig_vdv2019, fig_falcon, fig_skysails, fig_awespa,
              fig_products, fig_products_half, fig_falcon_reel_in):
        f(r)


if __name__ == '__main__':
    main()
