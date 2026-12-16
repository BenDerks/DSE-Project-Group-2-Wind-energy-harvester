"""
operating_points.py - Operating point of the current kite in every wind bin
===========================================================================

Prints, for the kite in values.json (projected_area) and the selected design, the optimal
cycle in every wind bin: reel-out speed, tether force, reel-out power and cycle power.
Ends with the maximum reel-out speed and power that the design actually uses.

Run from the repository root:
    python kite/operating_points.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root: kite package, values.py

from values import get                                            # noqa: E402
from kite import model as km, wind                                # noqa: E402
from kite.model.sizing import mean_power                          # noqa: E402
from kite.studies.settings import SELECTED                        # noqa: E402

df = wind.assign_classes(wind.load_data())
dist = wind.class_distributions(df)
cls = SELECTED['cls']
z_site = wind.class_elevations(df)[cls]
zmin, zmax, Fmax = SELECTED['zmin'], SELECTED['zmax'], SELECTED['Fmax']
S = get('kite', 'projected_area')

geo = km.geometry(zmin, zmax, Fmax, km.P, z_site)
vs, pj = wind.wind_bins(dist, cls, geo['zbar'])
P_mean, curve = mean_power(S, geo, Fmax, vs, pj, p=km.P)

print(f'Kite S = {S:.1f} m2, F_max = {Fmax / 1e3:.0f} kN, v_max = {km.P["vmax"]:.0f} m/s, '
      f'mean power {P_mean / 1e3:.2f} kW\n')
print(f'{"v_w":>5} {"p [%]":>6} {"v_o":>6} {"F_o":>7} {"P_o":>7} {"P_c":>7} {"beta":>5}')
print(f'{"m/s":>5} {"":>6} {"m/s":>6} {"kN":>7} {"kW":>7} {"kW":>7} {"deg":>5}')

rows = []
for v, p, c in zip(vs, pj, curve):
    if isinstance(c, dict):
        rows.append((v, c['vo'], c['Fo'], c['Po'], c['Pc']))
        print(f'{v:5.1f} {p * 100:6.2f} {c["vo"]:6.2f} {c["Fo"] / 1e3:7.1f} '
              f'{c["Po"] / 1e3:7.1f} {c["Pc"] / 1e3:7.1f} {c["beta"]:5.1f}')
    else:
        print(f'{v:5.1f} {p * 100:6.2f}   (does not fly)')

if rows:
    r = np.array(rows)
    i_v, i_p, i_c = r[:, 1].argmax(), r[:, 3].argmax(), r[:, 4].argmax()
    print(f'\nMax reel-out speed used : {r[i_v, 1]:.2f} m/s  (at v_w = {r[i_v, 0]:.1f} m/s)')
    print(f'Max reel-out power      : {r[i_p, 3] / 1e3:.1f} kW  (at v_w = {r[i_p, 0]:.1f} m/s)')
    print(f'Rated (max cycle) power : {r[i_c, 4] / 1e3:.1f} kW  (at v_w = {r[i_c, 0]:.1f} m/s)')
