"""
design.py - The selected kite design: size it and write its values to values.json
==================================================================================

The selected design (SELECTED in studies/settings.py: wind class, flying heights, F_max) is
sized for the system's target mean power (values.json: system.target_power), and the values
the other codes need are written to the 'kite' section of values.json.

    python kite/run.py            sizes the selected design and writes values.json

Power is MECHANICAL power at the winch drum (the kite model's boundary): generator and
electrical losses are not included (kite.power_boundary in values.json says so).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for values.py
from values import get, put                                       # noqa: E402

from . import model as km                                         # noqa: E402
from . import wind                                                # noqa: E402
from .studies.settings import S_MAX, SELECTED                     # noqa: E402


def size_selected():
    """
    Size the selected design for the system target power.

    Output (dict): the size_kite() result, plus 'case' (the design inputs), 'vs' and 'pj'
    (wind bins and probabilities at the mean altitude) and 'P_curve' [W] (cycle power per bin,
    0 where the kite does not fly).
    """
    df = wind.assign_classes(wind.load_data())
    dist = wind.class_distributions(df)
    cls = SELECTED['cls']
    z_site = wind.class_elevations(df)[cls]
    zmin, zmax, Fmax = SELECTED['zmin'], SELECTED['zmax'], SELECTED['Fmax']
    P_target = get('system', 'target_power') * 1e3                # [kW] -> [W]

    geo = km.geometry(zmin, zmax, Fmax, km.P, z_site)
    vs, pj = wind.wind_bins(dist, cls, geo['zbar'])
    res = km.size_kite(zmin, zmax, Fmax, P_target, vs, pj, S_hi=S_MAX, z_site=z_site)
    if res is None:
        raise ValueError(f'selected design {SELECTED} reaches {P_target / 1e3:.0f} kW only '
                         f'with a kite above S_MAX = {S_MAX} m2')
    P_curve = np.array([c['Pc'] if isinstance(c, dict) else 0.0 for c in res['curve']])
    Po_curve = np.array([c['Po'] if isinstance(c, dict) else 0.0 for c in res['curve']])
    return dict(res, case=dict(SELECTED, z_site=z_site, P_target=P_target), vs=vs, pj=pj,
                P_curve=P_curve, Po_curve=Po_curve)


def write_values(r=None):
    """Write the selected design to the 'kite' section of values.json (sizes it if r is None)."""
    r = size_selected() if r is None else r
    c, geo = r['case'], r['geo']
    put('kite',
        power_boundary=('mechanical power at the winch drum (before the generator)', '-'),
        wind_class=(wind.CLASS_NAMES[c['cls'] - 1], '-'),
        projected_area=(round(r['S'], 2), 'm^2'),
        flat_area=(round(r['A'], 2), 'm^2'),
        flying_height_min=(c['zmin'], 'm'),
        flying_height_max=(c['zmax'], 'm'),
        mean_altitude=(round(geo['zbar'], 1), 'm'),
        max_tether_force=(c['Fmax'], 'N'),
        cut_in=(round(r['v_in'], 2), 'm/s'),
        cut_out=(round(r['v_out'], 2) if r['v_out'] is not None else None, 'm/s'),
        mean_power=(round(r['P_mean'] / 1e3, 2), 'kW'),
        rated_power=(round(float(r['P_curve'].max()) / 1e3, 2), 'kW'),
        max_reel_out_power=(round(float(r['Po_curve'].max()) / 1e3, 2), 'kW'),
        mass=(round(r['m'], 1), 'kg'),
        tether_mass=(round(geo['mt_tot'], 1), 'kg'),
        tether_diameter=(round(geo['dt'] * 1e3, 2), 'mm'),
        tether_length=(round(geo['rmax'], 1), 'm'),
        loading_factor=(round(r['LF'], 3), '-'),
        kite_lifetime=(round(r['kite_life_yr'], 2), 'yr'),
        power_curve_v=(r['vs'].round(2), 'm/s'),
        power_curve_P=((r['P_curve'] / 1e3).round(3), 'kW'),
        )
    return r
