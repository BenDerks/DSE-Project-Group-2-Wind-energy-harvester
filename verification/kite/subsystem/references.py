"""
references.py - Published data the kite model is compared with, and shared helpers
==================================================================================

Every number comes from a public source (named next to it). Values NOT in the source are
marked ASSUMED, with the reason.

    FALCON     Kitepower Falcon 100 kW, product brochure, product page and power curve
    SKYSAILS   SkySails Power PN-14 (Venyo): data-sheet system, measured power curve
    ETA        drivetrain efficiency: model mechanical power -> electrical, for products that
               report electrical values

The other references have their own files:
    three_regime.py         independent massless reference model (Luchsinger 2013; Schmehl, awe_on_mars)
    vdv2019.py              two measured pumping cycles and the published model results
                            (van der Vlugt et al. 2019)
    data/awespa_v3_25_qsm.csv   power curves of the AWESPA inertia-free QSM (awegroup)

Helpers: model_curve() (power curve of the kite model with a reference's inputs), skysails_model(),
falcon_model(), rayleigh().
"""

from math import radians, sin

import numpy as np

from kite import model as km

# ---------------------------------------------------------------------------------------
# Kitepower Falcon
# ---------------------------------------------------------------------------------------
# Sources:
#   [B] Kitepower, "New powerful ways - The Kitepower Falcon 100 kW", product brochure,
#       https://thekitepower.com/resources/product/New%20Powerful%20Ways%20-%20The%20Kitepower%20Falcon%20100kW.pdf
#   [C] Schmehl, AWE course slides, lecture 3, prototype table
#       https://awecourse.github.io/slides/awe03.html
#   [U] power curve figure supplied by the user (100 m2 kite, 350 m tether), read off by eye
#       (accuracy about +-3 kW). The brochure states that its power values are electrical.
#   [K] Kitepower, "The Falcon" product page, https://thekitepower.com/the-falcon/: kite
#       "Size Flat: 100 m2, Force: 3.5 t"; cycle 100 s, 130 kW for 80% (reel-out), -20 kW for 20%
#   [T] Salma, Friedl & Schmehl (2020), Wind Energy 23, 434, Sect. 2.1.4: "The tether of the
#       commercial 100-kW system has a diameter of 14 mm"; the wind is measured 6 m above ground
#   [D] Dyneema SK78 12-strand rope, 14 mm (DYNICE 78, Certex/Mennens data sheets): 12.5 kg/100 m
#   [L] TU Delta, "Power kite design - how does it work?": the 60 m2 kite weighs 60 kg
#   [V] van der Vlugt et al. (2019): roughness length z0 = 0.07 m for the log wind profile
FALCON = dict(
    curve_v=np.array([0, 1, 2, 3, 4, 5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12, 13, 14,
                      15, 17, 20, 25], dtype=float),                                   # [U]
    curve_P=np.array([-6.5, -5.5, -4, -2, 1, 5, 14, 21, 32, 50, 66, 79, 90, 97, 103, 110,
                      114, 116.5, 118, 119, 120.5, 122, 123.5]) * 1e3,                # [U] W
    curve_area_flat=100.0,          # [m2]  kite of the curve                       [U] [K]
    area_flat_V9=(60.0, 80.0),      # [m2]  flat area of the V9 kite variants            [B]
    area_proj_V9=(47.0, 62.0),      # [m2]  projected area of the V9 variants            [B]
    mass_60=73.0,                   # [kg]  kite incl. control unit and bridle, 60 m2    [C]
                                    #       (consistent with 60 kg kite [L] + 23 kg KCU [B])
    F_max=50e3,                     # [N]   nominal traction force of the 100 kW system's 14 mm
                                    #       tether [T]. The product page lists "Force: 3.5 t" [K];
                                    #       with 3.5 t the 130 kW reel-out lasts 34-55 s, with 50 kN
                                    #       it lasts the brochure's 80 s (84 s in the model).
    d_tether=0.014,                 # [m]   tether of the commercial 100 kW system       [T]
    tether_mass_per_m=0.125,        # [kg/m] 14 mm Dyneema SK78 rope                     [D]
    r_max=350.0,                    # [m]   tether length                                [B]
    r_min=100.0,                    # [m]   ASSUMED: not given. Chosen so that reel-out at 130 kW
                                    #       and 50 kN (3 m/s) lasts the brochure's 80 s [K]:
                                    #       250 m stroke, 100-350 m (the model gives 84 s)
    P_reel_out_el=130e3,            # [W]   electrical power during reel-out at rated [B] [K]
    P_reel_in_el=20e3,              # [W]   electrical power drawn during reel-in        [K]
    reel_out_share=0.8,             # [-]   share of the 100 s cycle spent reeling out    [K]
    P_rated_el=100e3,               # [W]   nominal power                                [B]
    AEP=450e6 * 3600,               # [J]   yearly energy output (wind not specified)     [B]
    wind_height='not stated',       #       no reference height on the power curve        [B]
    z_ref=10.0,                     # [m]   ASSUMED wind height of the curve: the standard 10 m
                                    #       of wind measurements (Kitepower's own sensor is at 6 m [T])
    z0=0.07,                        # [m]   roughness length                              [V]
)
# Wind height of the curve: the brochure gives none ("rated 7 m/s", launch from 5 m/s). At
# flight height the curve would be impossible: 66 kW electrical at 8 m/s is 93% of Loyd's ideal
# crosswind power of this kite before any loss. falcon_model(z_ref=FALCON['z_ref']) reads the
# curve's wind at 10 m and scales it to the mean flight height (95 m) with the log profile (x1.45).
# The kite is a leading-edge inflatable (LEI) kite like the TU Delft V3, so the model's own
# aerodynamics are kept (reel-out L/D 4.5, reel-in C_L 0.2).
# With these inputs the reel-out matches the brochure cycle (130 kW for 84 s against 80 s; cycle
# 113 s against 100 s). The model levels off at about 78 kW, the brochure at 100-120 kW: the
# model's reel-in draws 73-81 kW for 27 s, the brochure 20 kW for 20 s (3% of the reel-out energy
# against 19-25%), and the brochure curve (110-120 kW above 11 m/s) also exceeds the brochure's own
# 100 kW nominal cycle. plots.py (8_falcon_reel_in_sensitivity.png) shows the reel-in sensitivity.


def falcon_model(vs, z_ref=None, p_over=None):
    """
    Kite model with the Falcon inputs [W, electrical] at the curve's wind speeds vs [m/s].
    z_ref : height [m] at which the curve's wind is measured; None = at the mean flight height.
    p_over: model parameters to override (sensitivity runs, e.g. dict(CLi=0.1)).
    The tether is Kitepower's (14 mm), not one sized from F_max.
    """
    fa = FALCON
    beta = km.P['beta_o']
    zmin, zmax = fa['r_min'] * sin(radians(beta)), fa['r_max'] * sin(radians(beta))
    A = fa['curve_area_flat']
    S = A * fa['area_proj_V9'][0] / fa['area_flat_V9'][0]
    m = fa['mass_60'] / 60.0 * A                                          # ASSUMED: mass ~ area
    d, mpm = fa['d_tether'], fa['tether_mass_per_m']
    p = dict(km.P, P_gen_max=fa['P_reel_out_el'] / ETA, rho_t=mpm / (np.pi / 4 * d**2), **(p_over or {}))
    shear = 1.0
    if z_ref is not None:
        shear = np.log(0.5 * (zmin + zmax) / fa['z0']) / np.log(z_ref / fa['z0'])
    return model_curve(np.asarray(vs) * shear, S, m, zmin, zmax, fa['F_max'], p, eta=ETA,
                       geo_update=dict(dt=d, mt=mpm * 0.5 * (fa['r_min'] + fa['r_max']),
                                       mt_tot=mpm * fa['r_max']))


# ---------------------------------------------------------------------------------------
# SkySails Power PN-14 (Venyo)
# ---------------------------------------------------------------------------------------
# Sources:
#   [S] SkySails Power, "Data sheet Venyo (PN-14)", REV.2, 05/2025,
#       https://skysails-power.com/wp-content/uploads/2025/05/SkySails-Power-Data-sheet-Venyo-PN-14.pdf
#       Used for the SYSTEM only (kite, tether, generator). Its performance claims (760 MWh/yr,
#       "up to 200 kW") are not used: they do not match SkySails' own measured curve.
#   [C] Schmehl, AWE course slides, lecture 3 (projected vs flat area of the PN-14 kite)
#   [J] Joshi, Schmehl & Kruijff (2024), WES 9, 2195: SkySails' reference height is 200 m
#   [W] SkySails PN-14 power curve measured by Windtest Grevenbroich to IEC 61400-12-1
#       (Bartsch et al. 2024; read off the SkySails slide): data/skysails_pn14_windtest.csv.
#       IEC 61400-12-1 measures electrical output, so the model is compared in electrical power.
#   [R] Dyneema SK78 12-strand rope, 14 mm (DYNICE 78, Certex data sheet): minimum breaking
#       load 19.6 t; other suppliers 14.5-21.8 t
#   [F] "On the kite-platform interactions in offshore airborne wind energy systems" (2024),
#       arXiv:2401.05950: tether of a PN-14-based system sized for a breaking load of 4 times
#       the maximum traction force
SKYSAILS = dict(
    area_flat=170.0,                # [m2]                                               [S]
    proj_over_flat=90.0 / 180.0,    # [-]   projected / flat area of the PN-14 kite      [C]
    mass=52.0 + 55.0,               # [kg]  kite (35-52 kg, largest) + control pod 55 kg [S]
    d_tether=0.014,                 # [m]                                                [S]
    tether_mass_per_m=0.245,        # [kg/m]                                             [S]
    r_max=800.0,                    # [m]                                                [S]
    z_flight=200.0,                 # [m]   reference height of the wind                 [J]
    rho=1.2,                        # [kg/m3] as in SkySails' own yield figures          [S]
    P_gen=380e3,                    # [W]   installed generator power                    [S]
    L_D=5.5,                        # [-]   CALIBRATED: reel-out L/D of the PN-14 ram-air kite,
                                    #       fitted to the measured curve [W] (the only fitted value;
                                    #       the model's 4.5 is the TU Delft V3 LEI kite incl. turns,
                                    #       a different kite type). 4.5 gives -25 to -45% at 7-11 m/s.
    F_max=200e3 / 4,                # [N]   no published force limit. Minimum breaking load of a
                                    #       14 mm Dyneema rope, about 200 kN [R], divided by a
                                    #       safety factor of 4 [F]. (Before: our own allowable
                                    #       stress 700 MPa x 14 mm = 108 kN, which let the model
                                    #       rise to 250 kW where the measured curve is flat at
                                    #       about 120 kW.)
)


def skysails_model(vs, eta=None):
    """
    Kite model with the PN-14 inputs at the wind speeds vs [m/s] (wind at 200 m) [W].
    eta: drivetrain efficiency (None = mechanical power; ETA to compare with [W]).
    The tether is the data-sheet tether (14 mm, 245 g/m), not one sized from F_max.
    """
    sk = SKYSAILS
    beta = km.P['beta_o']
    zmax = sk['r_max'] * sin(radians(beta))
    zmin = 2 * sk['z_flight'] - zmax                          # average height 200 m
    d, mpm = sk['d_tether'], sk['tether_mass_per_m']
    rbar = 0.5 * (zmin + zmax) / sin(radians(beta))
    p = dict(km.P, rho_t=mpm / (np.pi / 4 * d**2), P_gen_max=sk['P_gen'],
             CDko=km.P['CLo'] / sk['L_D'])                    # ram-air kite: calibrated L/D
    return model_curve(vs, sk['area_flat'] * sk['proj_over_flat'], sk['mass'], zmin, zmax,
                       sk['F_max'], p, eta=eta,
                       geo_update=dict(rho=sk['rho'], dt=d, mt=mpm * rbar,
                                       mt_tot=mpm * sk['r_max']))


# ---------------------------------------------------------------------------------------
# Drivetrain efficiency (mechanical at the drum -> electrical)
# ---------------------------------------------------------------------------------------
# Source: Joshi, Schmehl & Kruijff (2024), WES 9, 2195, Sect. 2.6.1: gearbox 95% and power
# converter 95% (assumed in the paper), generator up to ~95% near rated speed (supplier
# polynomial, Eq. 35). Reel-out: P_el = eta * P_mech; reel-in: P_el = P_mech / eta.
# Storage (another 95% plus a second converter in the paper) is left out: the products report
# ground-station output.
ETA = 0.95 * 0.95 * 0.95


def falcon_curve(v):
    """Published Falcon power curve [W] at wind speeds v (linear between read-off points)."""
    return np.interp(v, FALCON['curve_v'], FALCON['curve_P'])


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------
V_GRID = np.arange(1.0, 25.01, 0.5)          # [m/s] wind speeds of the comparisons


def model_curve(vs, S, m, zmin, zmax, Fmax, p, eta=None, geo_update=None):
    """
    Power curve of the kite model at the wind speeds vs.

    Inputs: S [m2] projected area, m [kg] airborne mass, zmin/zmax [m], Fmax [N], p parameters,
        eta drivetrain efficiency (None = mechanical power),
        geo_update values that override geometry() (e.g. known tether diameter, air density).
    Output: cycle power [W] per wind speed (0 below cut-in / above cut-out).
    """
    p = dict(p, w=m / S)
    geo = km.geometry(zmin, zmax, Fmax, p)
    if geo_update:
        geo.update(geo_update)
    out = []
    for v in vs:
        op = km.operating_point(v, S, geo, Fmax, p)
        if not isinstance(op, dict):
            out.append(0.0)
            continue
        if eta is None:
            out.append(op['Pc'])
            continue
        dl_o = max(geo['dl'] - op.get('dlx', 0.0), 0.0)
        E_o = op['Po'] * dl_o / op['vo'] + op.get('Ex', 0.0)
        T = op['to'] + op['ti'] + op['tx']
        out.append((eta * E_o - op['Ei'] / eta) / T)
    return np.array(out)


def rayleigh(mean, vs):
    """Bin probabilities of a Rayleigh distribution (Weibull k = 2) on the grid vs."""
    return km.weibull_bins(mean, 2.0, vs, vs[1] - vs[0])
