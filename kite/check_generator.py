"""
check_generator.py - Effect of a generator limit on the selected kite design
============================================================================

The kite model normally runs without a generator limit (P_gen_max = None), so the reel-out
power is only capped by F_max * v_max (50 kN * 10 m/s = 500 kW). This script caps the
mechanical reel-out power at the generator rating and compares:

    1. the current kite (same area) with the generator limit: mean power and power curve
    2. the kite area needed to reach the target mean power again with the generator limit

Run from the repository root:
    python kite/check_generator.py            (default 150 kW)
    python kite/check_generator.py 200        (generator rating in kW)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: kite package, values.py

from values import get                                            # noqa: E402
from kite import model as km, wind                                # noqa: E402
from kite.model.sizing import mean_power                          # noqa: E402
from kite.studies.settings import S_MAX, SELECTED                 # noqa: E402

P_GEN = float(sys.argv[1]) * 1e3 if len(sys.argv) > 1 else 150e3  # [W] generator rating

df = wind.assign_classes(wind.load_data())
dist = wind.class_distributions(df)
cls = SELECTED['cls']
z_site = wind.class_elevations(df)[cls]
zmin, zmax, Fmax = SELECTED['zmin'], SELECTED['zmax'], SELECTED['Fmax']
P_target = get('system', 'target_power') * 1e3
S_now = get('kite', 'projected_area')

p_gen = dict(km.P, P_gen_max=P_GEN)
geo = km.geometry(zmin, zmax, Fmax, p_gen, z_site)
vs, pj = wind.wind_bins(dist, cls, geo['zbar'])


def curves(curve):
    Pc = np.array([c['Pc'] if isinstance(c, dict) else 0.0 for c in curve])
    Po = np.array([c['Po'] if isinstance(c, dict) else 0.0 for c in curve])
    return Pc, Po


# 1. Current kite, without and with the generator limit
P_free, curve_free = mean_power(S_now, km.geometry(zmin, zmax, Fmax, km.P, z_site), Fmax, vs, pj, p=km.P)
P_capped, curve_capped = mean_power(S_now, geo, Fmax, vs, pj, p=p_gen)
Pc_f, Po_f = curves(curve_free)
Pc_c, Po_c = curves(curve_capped)

print(f'Generator limit: {P_GEN / 1e3:.0f} kW (mechanical reel-out power)')
print(f'Current kite S = {S_now:.1f} m2')
print(f'  mean power   no limit {P_free / 1e3:6.2f} kW   with limit {P_capped / 1e3:6.2f} kW')
print(f'  rated (max cycle) power   {Pc_f.max() / 1e3:6.1f} kW   ->   {Pc_c.max() / 1e3:6.1f} kW')
print(f'  max reel-out power        {Po_f.max() / 1e3:6.1f} kW   ->   {Po_c.max() / 1e3:6.1f} kW')
over = vs[Po_f > P_GEN]
if over.size:
    print(f'  reel-out power exceeds the generator from {over.min():.1f} m/s '
          f'({pj[Po_f > P_GEN].sum() * 100:.1f} % of the time)')

# 2. Kite area needed for the target mean power with the generator limit
res = km.size_kite(zmin, zmax, Fmax, P_target, vs, pj, S_hi=S_MAX, p=p_gen, z_site=z_site)
if res is None:
    print(f'With the limit, even S_MAX = {S_MAX} m2 does not reach {P_target / 1e3:.0f} kW')
else:
    print(f'Kite area for {P_target / 1e3:.0f} kW mean with the limit: {res["S"]:.1f} m2 '
          f'({(res["S"] / S_now - 1) * 100:+.1f} %)')
