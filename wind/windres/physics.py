"""Atmospheric physics helpers: wind speed, air density, height conversion, power density.

All inputs/outputs are SI unless the name says otherwise:
    speeds [m/s], heights [m above ground level], pressure [Pa], temperature [K], density [kg/m^3].

Height conversion methods (see docs/METHODS.md for equations and limits):
    direct              source height equals requested height (ERA5 10 m or 100 m)
    log_interp          10 m < h < 100 m, linear in ln(z) between the two ERA5 levels (hourly)
    power_law_hourly    h > 100 m, power law with hourly shear exponent alpha(t) estimated from 10/100 m
    power_law_median    h > 100 m, power law with the point's median valid alpha (estimated, constant)
    power_law_fixed     h > 100 m, power law with a user-assumed constant alpha
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

R_D = 287.05  # J/(kg K) dry air gas constant
R_V = 461.5  # J/(kg K) water vapour gas constant
G0 = 9.80665  # m/s^2
LAPSE_RATE = 0.0065  # K/m, ICAO standard tropospheric lapse rate (assumption)
RHO_STD = 1.225  # kg/m^3, ISA sea-level density (fallback assumption)

Z_LO = 10.0  # ERA5 single-level wind heights [m]
Z_HI = 100.0
MAX_HEIGHT_M = 500.0


def wind_speed(u, v):
    """Horizontal wind speed V = sqrt(u^2 + v^2) [m/s]. NaN propagates."""
    return np.hypot(np.asarray(u, dtype=float), np.asarray(v, dtype=float))


def vapour_pressure_pa(dewpoint_k):
    """Actual vapour pressure from dewpoint (Bolton 1980, over water) [Pa]."""
    td_c = np.asarray(dewpoint_k, dtype=float) - 273.15
    return 611.2 * np.exp(17.67 * td_c / (td_c + 243.5))


def air_density_surface(sp_pa, t2m_k, d2m_k=None):
    """Moist-air density near the surface [kg/m^3] from ERA5 sp, t2m and (optionally) d2m.

    rho = (p - e)/(R_d T) + e/(R_v T). Without dewpoint, dry air is assumed (e = 0).
    """
    p = np.asarray(sp_pa, dtype=float)
    t = np.asarray(t2m_k, dtype=float)
    e = np.zeros_like(p) if d2m_k is None else vapour_pressure_pa(d2m_k)
    return (p - e) / (R_D * t) + e / (R_V * t)


def density_ratio_with_height(t2m_k, z_m, z_ref_m=2.0, lapse=LAPSE_RATE):
    """rho(z)/rho(z_ref) for a hydrostatic atmosphere with constant lapse rate (assumption).

    T(z) = T_ref - lapse (z - z_ref);  p(z)/p_ref = (T/T_ref)^(g/(R_d lapse));
    rho(z)/rho_ref = (p/p_ref) (T_ref/T) = (T/T_ref)^(g/(R_d lapse) - 1).
    """
    t_ref = np.asarray(t2m_k, dtype=float)
    t_z = t_ref - lapse * (z_m - z_ref_m)
    expo = G0 / (R_D * lapse) - 1.0
    return (t_z / t_ref) ** expo


def power_density(rho, v):
    """Instantaneous wind power density 0.5 rho V^3 [W/m^2]."""
    return 0.5 * np.asarray(rho, dtype=float) * np.asarray(v, dtype=float) ** 3


def shear_exponent(v_lo, v_hi, z_lo=Z_LO, z_hi=Z_HI, v_min=1.0):
    """Hourly power-law exponent alpha = ln(V_hi/V_lo)/ln(z_hi/z_lo).

    Undefined (NaN) where either speed is below v_min [m/s] or missing.
    """
    v_lo = np.asarray(v_lo, dtype=float)
    v_hi = np.asarray(v_hi, dtype=float)
    ok = (v_lo >= v_min) & (v_hi >= v_min) & np.isfinite(v_lo) & np.isfinite(v_hi)
    alpha = np.full(v_lo.shape, np.nan)
    alpha[ok] = np.log(v_hi[ok] / v_lo[ok]) / np.log(z_hi / z_lo)
    return alpha


def log_interp(v_lo, v_hi, z, z_lo=Z_LO, z_hi=Z_HI):
    """Speed linear in ln(z) between two levels (interpolation only)."""
    w = np.log(z / z_lo) / np.log(z_hi / z_lo)
    return np.asarray(v_lo, float) + (np.asarray(v_hi, float) - np.asarray(v_lo, float)) * w


@dataclass
class ShearConfig:
    method: str = "power_law_hourly"  # power_law_hourly | power_law_median | power_law_fixed
    alpha_fixed: float = 1.0 / 7.0  # ASSUMED value, only used by power_law_fixed / as last-resort fallback
    v_min_m_s: float = 1.0  # alpha undefined if V10 or V100 below this
    alpha_valid_min: float = -0.2  # hourly alpha outside this range is treated as invalid ...
    alpha_valid_max: float = 0.8  # ... and replaced by the point-median alpha (flagged, not clipped)


@dataclass
class DensityConfig:
    method: str = "era5_moist_hydrostatic"  # era5_moist_hydrostatic | era5_dry_hydrostatic | constant
    rho_constant: float = RHO_STD
    lapse_rate_k_per_m: float = LAPSE_RATE


@dataclass
class HeightResult:
    speed: np.ndarray
    rho: np.ndarray
    info: dict = field(default_factory=dict)


def convert_to_height(raw: pd.DataFrame, height_m: float, shear: ShearConfig, dens: DensityConfig) -> HeightResult:
    """Transform an hourly raw ERA5 frame to wind speed and density at `height_m` AGL.

    `raw` needs columns u10, v10, u100, v100; optional sp, t2m, d2m, blh.
    Returns speed/rho arrays aligned with raw rows plus an `info` dict that records the method,
    parameters and validity/uncertainty flags. Never modifies `raw`.
    """
    h = float(height_m)
    if not (Z_LO <= h <= MAX_HEIGHT_M):
        raise ValueError(f"height_m must be within [{Z_LO}, {MAX_HEIGHT_M}] m AGL, got {h}")
    v10 = wind_speed(raw["u10"], raw["v10"])
    v100 = wind_speed(raw["u100"], raw["v100"])
    info: dict = {"height_m": h, "source_heights_m": [Z_LO, Z_HI]}

    alpha = shear_exponent(v10, v100, v_min=shear.v_min_m_s)
    valid_alpha = alpha[np.isfinite(alpha) & (alpha >= shear.alpha_valid_min) & (alpha <= shear.alpha_valid_max)]
    alpha_median = float(np.median(valid_alpha)) if valid_alpha.size else float("nan")
    info.update(
        alpha_median=alpha_median,
        alpha_p10=float(np.percentile(valid_alpha, 10)) if valid_alpha.size else float("nan"),
        alpha_p90=float(np.percentile(valid_alpha, 90)) if valid_alpha.size else float("nan"),
        frac_alpha_undefined=float(np.mean(~np.isfinite(alpha))) if alpha.size else float("nan"),
        frac_alpha_out_of_range=float(np.mean(np.isfinite(alpha) & ((alpha < shear.alpha_valid_min) | (alpha > shear.alpha_valid_max)))) if alpha.size else float("nan"),
    )

    if h == Z_LO:
        speed, method, extrap = v10, "direct", False
    elif h == Z_HI:
        speed, method, extrap = v100, "direct", False
    elif h < Z_HI:
        speed, method, extrap = log_interp(v10, v100, h), "log_interp", False
    else:
        extrap = True
        ratio = np.log(h / Z_HI)
        if shear.method == "power_law_fixed":
            a = np.full(v100.shape, shear.alpha_fixed)
            info["alpha_source"] = "assumed_constant"
            frac_fallback = 0.0
        else:
            fallback = alpha_median if np.isfinite(alpha_median) else shear.alpha_fixed
            info["alpha_fallback_value"] = fallback
            info["alpha_fallback_is_assumed"] = not np.isfinite(alpha_median)
            if shear.method == "power_law_median":
                a = np.full(v100.shape, fallback)
                info["alpha_source"] = "estimated_point_median"
                frac_fallback = 0.0
            elif shear.method == "power_law_hourly":
                ok = np.isfinite(alpha) & (alpha >= shear.alpha_valid_min) & (alpha <= shear.alpha_valid_max)
                a = np.where(ok, alpha, fallback)
                info["alpha_source"] = "estimated_hourly"
                frac_fallback = float(np.mean(~ok & np.isfinite(v100))) if v100.size else 0.0
            else:
                raise ValueError(f"unknown shear method {shear.method!r}")
        info["frac_hours_alpha_fallback"] = frac_fallback
        speed = v100 * np.exp(a * ratio)
        method = shear.method
    info["height_method"] = method
    info["extrapolated"] = bool(extrap)
    if "blh" in raw.columns:
        blh = np.asarray(raw["blh"], dtype=float)
        info["frac_hours_height_above_blh"] = float(np.nanmean(h > blh)) if np.isfinite(blh).any() else float("nan")
    else:
        info["frac_hours_height_above_blh"] = float("nan")

    # Density
    have_thermo = all(c in raw.columns for c in ("sp", "t2m")) and np.isfinite(raw["sp"]).any()
    if dens.method in ("era5_moist_hydrostatic", "era5_dry_hydrostatic") and have_thermo:
        moist = dens.method == "era5_moist_hydrostatic" and "d2m" in raw.columns
        rho_s = air_density_surface(raw["sp"], raw["t2m"], raw["d2m"] if moist else None)
        rho = rho_s * density_ratio_with_height(raw["t2m"], h, lapse=dens.lapse_rate_k_per_m)
        info["density_method"] = "era5_moist_hydrostatic" if moist else "era5_dry_hydrostatic"
    else:
        rho = np.full(v100.shape, dens.rho_constant)
        info["density_method"] = "constant_assumed"
        info["rho_constant"] = dens.rho_constant
    return HeightResult(speed=np.asarray(speed, float), rho=np.asarray(rho, float), info=info)
