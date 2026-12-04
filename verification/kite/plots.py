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
    3_falcon.png                   S3  Kitepower Falcon brochure curve vs kite model
    4_skysails.png                 S4  SkySails PN-14 data sheet and windtest curve vs kite model
    5_awespa.png                   S5  AWESPA power and reel-out force vs kite model
    6_awespa_reel_in.png           S5  AWESPA reel-in force, time and power vs kite model
    7_products_falcon_skysails.png S3 + S4 in one graph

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
                                                    falcon_curve, model_curve, rayleigh)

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
    r['S1'] = dict(v=V_GRID, ref=np.asarray(ref['P_c']), matched=matched, full=full, loyd=loyd)

    # S2 van der Vlugt et al. 2019 (test_vdv2019.py)
    r['S2'] = {n: dict(published=vdv.PUBLISHED[n], as_used=vdv.kite_model_as_used(n),
                       replica=vdv.replica(n)) for n in vdv.CASES}

    # S3 Kitepower Falcon (test_products.py)
    zmin, zmax = FALCON['r_min'] * sin(radians(beta)), FALCON['r_max'] * sin(radians(beta))
    A = FALCON['curve_area_flat']
    S = A * FALCON['area_proj_V9'][0] / FALCON['area_flat_V9'][0]
    fal = model_curve(V_GRID, S, FALCON['mass_60'] / 60 * A, zmin, zmax, FALCON['F_max'],
                      dict(km.P, P_gen_max=FALCON['P_reel_out_el'] / ETA), eta=ETA)
    vv = np.arange(0.25, 30, 0.5)
    r['S3'] = dict(v=V_GRID, model=fal, published=falcon_curve(V_GRID),
                   means={m: dict(published=float(np.sum(rayleigh(m, vv) * falcon_curve(vv))),
                                  model=float(np.sum(rayleigh(m, V_GRID) * fal))) for m in (5, 7, 9)})

    # S4 SkySails PN-14 (test_products.py) + windtest curve (data/skysails_pn14_windtest.csv)
    sk = SKYSAILS
    zmax = sk['r_max'] * sin(radians(beta))
    zmin = 2 * sk['z_flight'] - zmax
    d = sk['d_tether']
    sky = model_curve(V_GRID, sk['area_flat'] * sk['proj_over_flat'], sk['mass'], zmin, zmax,
                      km.P['sigma'] * pi / 4 * d**2,
                      dict(km.P, rho_t=sk['tether_mass_per_m'] / (pi / 4 * d**2), P_gen_max=sk['P_gen']),
                      geo_update=dict(rho=sk['rho']))
    i13 = int(np.argmin(abs(V_GRID - sk['v_rated'])))
    r['S4'] = dict(v=V_GRID, model=sky, aep_model=float(np.sum(rayleigh(9.0, V_GRID) * sky) * 8760),
                   aep_pub=sk['AEP_9'] / 3600, P13_model=float(sky[i13]), P13_pub=sk['P_rated_cycle'],
                   v_rated=sk['v_rated'], windtest=pd.read_csv(DATA / 'skysails_pn14_windtest.csv'))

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
                   F_ref=a['F_out_N'].to_numpy(), Fi_ref=a['F_in_N'].to_numpy(),
                   ti_ref=a['t_in_s'].to_numpy(), Pi_ref=np.abs(a['P_in_W'].to_numpy()),
                   P_model=np.nan_to_num(get('Pc')), F_model=np.nan_to_num(get('Fo')),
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
        rows.append(('S3', f'Falcon mean power, Rayleigh {m} m/s', [_pct(x['model'], x['published'])], -25, 25))
    rows.append(('S4', 'SkySails PN-14 annual energy (9 m/s)', [_pct(r['S4']['aep_model'], r['S4']['aep_pub'])], -25, 25))
    rows.append(('S4', 'SkySails PN-14 power at 13 m/s', [_pct(r['S4']['P13_model'], r['S4']['P13_pub'])], -25, 25))
    s5, v5 = r['S5'], r['S5']['v']
    below, above = (v5 >= 7) & (v5 <= 12), (v5 >= 14) & (v5 <= 25)
    rows.append(('S5', 'AWESPA power, 7-12 m/s', list(_pct(s5['P_model'][below], s5['P_ref'][below])), -10, 10))
    rows.append(('S5', 'AWESPA reel-out force, 7-12 m/s', list(_pct(s5['F_model'][below], s5['F_ref'][below])), -10, 10))
    rows.append(('S5', 'AWESPA power, 14-25 m/s', list(_pct(s5['P_model'][above], s5['P_ref'][above])), -25, 2))

    known = {'S3', 'S4'}                         # marked xfail in test_products.py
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
    s = r['S1']
    sel = (s['v'] >= 6) & (s['v'] <= 20)
    dev = _pct(s['full'][sel], s['ref'][sel])
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for key, lab, col, ls in [('ref', 'three-regime reference (massless, idealised)', C[0], '-'),
                              ('matched', 'kite model, matched to reference (massless)', C[1], '-'),
                              ('full', 'kite model, full (mass, transition)', C[2], '-'),
                              ('loyd', "Loyd's ideal crosswind power", C[3], '--')]:
        ax.plot(s['v'], s[key] / 1e3, color=col, ls=ls, label=lab, lw=1.6 if ls == '--' else 2)
    ax.set_ylim(0, s['ref'].max() / 1e3 * 1.35)
    ax.set_xlim(0, 26)
    ax.set_xlabel('wind speed [m/s]')
    ax.set_ylabel('cycle power [kW]')
    ax.legend(loc='upper left', fontsize=9)
    ax.set_title(f'S1  25 m² kite: the kite model stays below the idealised reference\n'
                 f'({-dev.max():.0f}-{-dev.min():.0f}% lower between 6 and 20 m/s) and below Loyd\'s limit')
    _style(ax)
    _note(fig, "Reference: Luchsinger (2013) three-regime model, port of R. Schmehl's awe_on_mars code: massless, "
               "no transition, no acceleration time, no climb at reel-in, so an upper bound.")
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
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(s['v'], s['published'] / 1e3, color=C[0], label='Kitepower Falcon brochure')
    ax.plot(s['v'], s['model'] / 1e3, color=C[1], label='kite model, Falcon data-sheet inputs')
    ax.set_xlim(0, 26)
    ax.set_ylim(bottom=0)
    ax.set_xlabel('wind speed [m/s]')
    ax.set_ylabel('electrical cycle power [kW]')
    ax.legend(loc='upper left', fontsize=9)
    lines = [f"Rayleigh {m} m/s: {x['model'] / 1e3:5.1f} vs {x['published'] / 1e3:5.1f} kW "
             f"({_pct(x['model'], x['published']):+.0f}%)" for m, x in s['means'].items()]
    ax.text(0.98, 0.05, 'Mean power, model vs brochure\n' + '\n'.join(lines), transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8.5, family='monospace',
            bbox=dict(facecolor='white', edgecolor='#dddddd'))
    ax.set_title('S3  Kitepower Falcon (100 kW): brochure power curve against the kite model')
    _style(ax)
    _note(fig, 'The brochure gives neither the wind reference height nor the kite L/D; the model uses the '
               'TU Delft V3 values (L/D 4.5). Drivetrain efficiency as in references.py.')
    _save(fig, '3_falcon.png')


def fig_skysails(r):
    s, w = r['S4'], r['S4']['windtest']
    meas, calc = w[w['kind'] == 'measured'], w[w['kind'] == 'calculated']
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(s['v'], s['model'] / 1e3, color=C[1], label='kite model, PN-14 data-sheet inputs')
    ax.plot(calc['v_ref_m_s'], calc['P_cycle_kW'], color=C[0], label='SkySails calculated curve')
    ax.plot(meas['v_ref_m_s'], meas['P_cycle_kW'], 'o', ms=6, color=C[0], mec='white', mew=1.2,
            label='SkySails measured (windtest)')
    ax.plot([s['v_rated']], [s['P13_pub'] / 1e3], marker='D', ms=8, color=C[2], ls='none',
            label='data sheet: "up to 200 kW" at 13 m/s')
    ax.set_xlim(0, 26)
    ax.set_ylim(0, max(s['model'].max() / 1e3, 200) * 1.1)
    ax.set_xlabel('wind speed at reference height (assumed 200 m) [m/s]')
    ax.set_ylabel('cycle power [kW]')
    ax.legend(loc='upper left', fontsize=9)
    ax.text(0.98, 0.05, f"Annual energy at 9 m/s mean (Rayleigh)\nmodel {s['aep_model'] / 1e6:.0f} MWh vs "
            f"data sheet {s['aep_pub'] / 1e6:.0f} MWh ({_pct(s['aep_model'], s['aep_pub']):+.0f}%)",
            transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, family='monospace',
            bbox=dict(facecolor='white', edgecolor='#dddddd'))
    ax.set_title('S4  SkySails PN-14: data sheet and windtest power curve against the kite model')
    _style(ax)
    _note(fig, 'Windtest points read off the SkySails Power slide "Externes Gutachten von windtest" '
               '(±0.1 m/s, ±2 kW); mechanical or electrical not stated.')
    _save(fig, '4_skysails.png')


def fig_awespa(r):
    s = r['S5']
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, (kr, kmod, unit, title) in zip(axs, [('P_ref', 'P_model', 'cycle power [kW]', 'Cycle power'),
                                                 ('F_ref', 'F_model', 'mean reel-out tether force [kN]',
                                                  'Reel-out force')]):
        ax.axvspan(7, 12, color=BAND, lw=0)
        ax.text(9.5, 0.03, 'test band\n7-12 m/s, ±10%', transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8, color=TXT2)
        ax.plot(s['v'], s[kr] / 1e3, color=C[0], label='AWESPA inertia-free QSM')
        ax.plot(s['v'], s[kmod] / 1e3, color=C[1], label='kite model')
        _end_label(ax, s['v'][-1], s[kr][-1] / 1e3, 'AWESPA', C[0], dy=7)
        _end_label(ax, s['v'][-1], s[kmod][-1] / 1e3, 'kite model', C[1], dy=-7)
        ax.set_xlim(3, 28)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('wind speed at 200 m [m/s]')
        ax.set_ylabel(unit)
        ax.set_title(title)
        _style(ax)
    axs[1].legend(loc='center right', fontsize=9)
    fig.suptitle('S5  TU Delft V3.25 kite: AWESPA against the kite model, same kite, tether and limits',
                 x=0.0, ha='left', fontsize=11, fontweight='bold')
    _note(fig, 'AWESPA optimises tether lengths and elevation per wind speed; the kite model flies 160-475 m at '
               '30°. Wind profile 4 (most uniform). Source: github.com/awegroup/AWESPA, example results.')
    fig.tight_layout()
    _save(fig, '5_awespa.png')


def fig_awespa_reel_in(r):
    s = r['S5']
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = [('Fi_ref', 'Fi_model', 1e-3, 'mean reel-in tether force [kN]', 'Reel-in force'),
              ('ti_ref', 'ti_model', 1.0, 'reel-in time [s]', 'Reel-in time'),
              ('Pi_ref', 'Pi_model', 1e-3, 'reel-in power used [kW]', 'Reel-in power')]
    for ax, (kr, kmod, f, ylab, title) in zip(axs, panels):
        ax.plot(s['v'], s[kr] * f, color=C[0], label='AWESPA inertia-free QSM')
        ax.plot(s['v'], s[kmod] * f, color=C[1], label='kite model')
        _end_label(ax, s['v'][-1], s[kr][-1] * f, 'AWESPA', C[0], dy=7)
        _end_label(ax, s['v'][-1], s[kmod][-1] * f, 'kite model', C[1], dy=-7)
        ax.set_xlim(4, 27)
        ax.set_ylim(bottom=0)
        ax.set_xlabel('wind speed at 200 m [m/s]')
        ax.set_ylabel(ylab)
        ax.set_title(title)
        _style(ax)
    axs[0].legend(loc='upper left', fontsize=9)
    fig.suptitle('S5  Reel-in of the TU Delft V3.25 kite: AWESPA against the kite model',
                 x=0.0, ha='left', fontsize=11, fontweight='bold')
    _note(fig, 'AWESPA optimises the reel-in force continuously; the kite model tries the forces in '
               'NUM["fi_ratios"] x F_max (at least Fi_min), hence the steps. Reel-in power as power drawn.')
    fig.tight_layout()
    _save(fig, '6_awespa_reel_in.png')


def fig_products(r):
    s3, s4, w = r['S3'], r['S4'], r['S4']['windtest']
    meas, calc = w[w['kind'] == 'measured'], w[w['kind'] == 'calculated']
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.plot(s3['v'], s3['published'] / 1e3, color=C[0], label='Kitepower Falcon: brochure curve (electrical)')
    ax.plot(s3['v'], s3['model'] / 1e3, color=C[0], ls='--', label='kite model, Falcon inputs (electrical)')
    ax.plot(calc['v_ref_m_s'], calc['P_cycle_kW'], color=C[1], label='SkySails PN-14: calculated curve')
    ax.plot(meas['v_ref_m_s'], meas['P_cycle_kW'], 'o', ms=6, color=C[1], mec='white', mew=1.2,
            label='SkySails PN-14: measured (windtest)')
    ax.plot(s4['v'], s4['model'] / 1e3, color=C[1], ls='--', label='kite model, PN-14 inputs (mechanical)')
    for x, y, t, dy in [(s3['v'][-1], s3['published'][-1] / 1e3, 'Falcon brochure', 6),
                        (s3['v'][-1], s3['model'][-1] / 1e3, 'model, Falcon', -2),
                        (calc['v_ref_m_s'].iloc[-1], calc['P_cycle_kW'].iloc[-1], 'PN-14 calculated', -8),
                        (s4['v'][-1], s4['model'][-1] / 1e3, 'model, PN-14', 0)]:
        ax.annotate(t, (x, y), xytext=(6, dy), textcoords='offset points', va='center', fontsize=9)
    ax.set_xlim(0, 29)
    ax.set_ylim(0, max(s4['model'].max() / 1e3, 130) * 1.08)
    ax.set_xlabel('wind speed [m/s]  (Falcon: height not stated; PN-14: reference height, assumed 200 m)')
    ax.set_ylabel('cycle power [kW]')
    ax.legend(loc='upper left', fontsize=8.5)
    ax.set_title('Kitepower Falcon and SkySails PN-14 against the kite model with their data-sheet inputs')
    _style(ax)
    _note(fig, 'Model inputs: data sheets where given (references.py), TU Delft V3 aerodynamics (L/D 4.5 '
               'reel-out) for both kites.', y=-0.03)
    _save(fig, '7_products_falcon_skysails.png')


def main():
    r = compute()
    for f in (fig_overview, fig_three_regime, fig_vdv2019, fig_falcon, fig_skysails, fig_awespa,
              fig_awespa_reel_in, fig_products):
        f(r)


if __name__ == '__main__':
    main()
