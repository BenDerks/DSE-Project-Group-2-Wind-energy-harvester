"""Reusable Python interface (independent of the web UI).

    from windres import WindResourceDatabase
    db = WindResourceDatabase("UNTRACKED/data/winddb")
    db.analyses()                                   # which analysis_ids exist, with settings
    locs = db.filter_locations(analysis_id="an_...", height_m=200, min_mean_speed_m_s=6,
                               low_wind_threshold_m_s=3, max_low_wind_event_hours=48, min_data_coverage=0.99)
    ts = db.get_wind_timeseries(locs.iloc[0]["location_id"], height_m=200, analysis_id="an_...")
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import analysis, physics, screening
from .grid import points_in_polygon
from .storage import Store

FILTER_FIELDS = {
    # kwarg prefix -> (stats column, comparison)
    "min_mean_speed_m_s": ("mean_speed_m_s", ">="), "max_mean_speed_m_s": ("mean_speed_m_s", "<="),
    "min_mean_pd_w_m2": ("mean_pd_w_m2", ">="), "max_mean_pd_w_m2": ("mean_pd_w_m2", "<="),
    "min_weibull_A": ("weibull_A", ">="), "max_weibull_A": ("weibull_A", "<="),
    "min_weibull_k": ("weibull_k", ">="), "max_weibull_k": ("weibull_k", "<="),
    "min_data_coverage": ("coverage", ">="),
    "min_p10_speed_m_s": ("p10_speed", ">="),
    "max_frac_below_threshold": ("frac_below_threshold", "<="),
    "max_low_wind_event_hours": ("max_low_event_h", "<="),
    "min_worst_window_mean_speed_m_s": ("worst_window_mean_speed_m_s", ">="),
    "max_interannual_cv": ("interannual_cv_speed", "<="),
    "max_frac_above_high_threshold": ("frac_above_high_threshold", "<="),
    "max_frac_hours_alpha_fallback": ("frac_hours_alpha_fallback", "<="),
}
LOWWIND_FIELDS = {"frac_below_threshold", "max_low_event_h"}


class WindResourceDatabase:
    def __init__(self, path, read_only: bool = False):
        self.store = Store(path, read_only=read_only)

    @classmethod
    def from_store(cls, store: Store) -> "WindResourceDatabase":
        obj = cls.__new__(cls)
        obj.store = store
        return obj

    # ------------------------------------------------------------ discovery
    def analyses(self) -> pd.DataFrame:
        return self.store.q("SELECT * FROM analyses ORDER BY created_utc")

    def datasets(self) -> pd.DataFrame:
        return self.store.q("SELECT * FROM datasets")

    def status(self) -> dict:
        q = self.store.q
        return {
            "gwa_files": int(q("SELECT COUNT(*) n FROM gwa_files WHERE status='ok'")["n"][0]),
            "era5_points": int(q("SELECT COUNT(DISTINCT point_id) n FROM era5_point_years WHERE status IN ('ok','partial')")["n"][0]),
            "era5_point_years_failed": int(q("SELECT COUNT(*) n FROM era5_point_years WHERE status='failed'")["n"][0]),
            "analyses": q("SELECT analysis_id, label FROM analyses").to_dict("records"),
            "synthetic_data_present": bool(q("SELECT COUNT(*) n FROM era5_point_years y JOIN datasets d USING(dataset_id) WHERE d.is_synthetic")["n"][0]),
            "integrity_problems": self.store.check_integrity(),
        }

    # ------------------------------------------------------------ screening
    def screen_gwa(self, countries, height_m=100, bbox=None, persist=False, **criteria):
        crit = {"height": height_m, **criteria}
        return screening.screen(self.store, countries, crit, bbox=bbox, persist=persist)

    # ------------------------------------------------------------ results
    def stats_table(self, analysis_id: str, height_m: float, period: str = "full") -> pd.DataFrame:
        """One row per ERA5 point with all statistics expanded, plus linked GWA representative location.
        Cached in memory until the analysis rows or the location links change (callers get a copy)."""
        ver = self.store.q("""SELECT (SELECT COUNT(*) FROM era5_stats WHERE analysis_id=?), (SELECT MAX(computed_utc) FROM era5_stats
                              WHERE analysis_id=?), (SELECT COUNT(*) FROM location_era5_link)""", [analysis_id, analysis_id]).iloc[0].tolist()
        key = (analysis_id, float(height_m), period, str(ver))
        cache = self.__dict__.setdefault("_stats_cache", {})
        if key not in cache:
            if len(cache) >= 8:
                cache.clear()
            cache[key] = self._stats_table(analysis_id, height_m, period)
        return cache[key].copy()

    def _stats_table(self, analysis_id: str, height_m: float, period: str = "full") -> pd.DataFrame:
        df = self.store.q("""SELECT s.*, p.lat AS era5_lat, p.lon AS era5_lon FROM era5_stats s
                             JOIN era5_points p USING(point_id)
                             WHERE analysis_id=? AND height_m=? AND period=?""", [analysis_id, float(height_m), period])
        if not len(df):
            return df
        ext = pd.DataFrame([json.loads(x) for x in df["stats_json"]])
        ext = ext[[c for c in ext.columns if c not in df.columns]]
        df = pd.concat([df.drop(columns=["stats_json"]), ext], axis=1)
        links = self.store.q("""SELECT l.point_id, l.location_id, l.distance_km, x.lat AS loc_lat, x.lon AS loc_lon, x.iso3
                                FROM location_era5_link l JOIN locations x USING(location_id)""")
        links = links.drop_duplicates("point_id")  # one representative per point for the table
        df = df.merge(links, on="point_id", how="left")
        df["location_id"] = df["location_id"].fillna(df["point_id"])
        gw = self.store.q("SELECT location_id, layer, height_m, value FROM gwa_point_values")
        if len(gw):
            gw["col"] = "gwa_" + gw["layer"].str.replace("-", "_").str.replace("combined_", "") + "_" + gw["height_m"].astype(str) + "m"
            wide = gw.pivot_table(index="location_id", columns="col", values="value").reset_index()
            df = df.merge(wide, on="location_id", how="left")
        return df

    def filter_locations(self, analysis_id: str, height_m: float, period: str = "full", logic: str = "and",
                         low_wind_threshold_m_s: float | None = None, bbox=None, polygon=None, countries=None,
                         return_all: bool = False, **criteria) -> pd.DataFrame:
        """Filter analysed ERA5 points. Criteria kwargs: see FILTER_FIELDS. Unknown kwargs raise.

        If `low_wind_threshold_m_s` differs from the analysis default, low-wind metrics are recomputed
        on demand from the stored series (and cached). With return_all=True every analysed point is
        returned with a boolean `passes` column instead of only the passing rows.
        """
        unknown = set(criteria) - set(FILTER_FIELDS)
        if unknown:
            raise TypeError(f"unknown filter(s) {unknown}; allowed: {sorted(FILTER_FIELDS)}")
        df = self.stats_table(analysis_id, height_m, period)
        if not len(df):
            return df
        a = analysis.analysis_config_from_store(self.store, analysis_id)
        if low_wind_threshold_m_s is not None and abs(low_wind_threshold_m_s - a.low_wind_threshold_m_s) > 1e-9:
            recs = [analysis.lowwind_on_demand(self.store, analysis_id, p, height_m, period, low_wind_threshold_m_s) for p in df["point_id"]]
            lw = pd.DataFrame(recs)
            for c in lw.columns:
                df[c] = lw[c].to_numpy()
        df["low_threshold_m_s"] = low_wind_threshold_m_s if low_wind_threshold_m_s is not None else a.low_wind_threshold_m_s
        conds = []
        for k, val in criteria.items():
            if val is None:
                continue
            col, op = FILTER_FIELDS[k]
            x = pd.to_numeric(df.get(col), errors="coerce")
            conds.append((x >= val) if op == ">=" else (x <= val))
        if conds:
            m = np.logical_and.reduce(conds) if logic == "and" else np.logical_or.reduce(conds)
        else:
            m = np.ones(len(df), bool)
        geo = np.ones(len(df), bool)
        if bbox is not None:
            w, s, e, n = bbox
            geo &= (df["era5_lon"] >= w) & (df["era5_lon"] <= e) & (df["era5_lat"] >= s) & (df["era5_lat"] <= n)
        if polygon is not None:
            geo &= points_in_polygon(df["era5_lon"].to_numpy(), df["era5_lat"].to_numpy(), polygon)
        if countries:
            cs = set(c.upper() for c in countries)
            geo &= df["iso3"].fillna("").isin(cs)
        df["passes"] = np.asarray(m, bool) & np.asarray(geo, bool)
        df["in_geography"] = np.asarray(geo, bool)
        return df if return_all else df[df["passes"]].reset_index(drop=True)

    # ------------------------------------------------------------ time series
    def resolve_point(self, location_or_point_id: str) -> str:
        if location_or_point_id.startswith("e5_"):
            return location_or_point_id
        r = self.store.q("SELECT point_id FROM location_era5_link WHERE location_id=?", [location_or_point_id])
        if not len(r):
            raise KeyError(f"no ERA5 link for {location_or_point_id}")
        return r.iloc[0, 0]

    def get_raw_timeseries(self, location_id: str, start=None, end=None) -> pd.DataFrame:
        return self.store.read_raw(self.resolve_point(location_id), start, end)

    def get_wind_timeseries(self, location_id: str, height_m: float, analysis_id: str | None = None,
                            start=None, end=None, include_raw: bool = False) -> pd.DataFrame:
        """Hourly series at height_m (UTC). Height/density methods come from analysis_id settings
        (or the defaults if None). Columns: time, speed_m_s, rho_kg_m3, pd_w_m2 (+ raw if requested).
        Metadata (method, flags) is attached as df.attrs['height_info']."""
        pid = self.resolve_point(location_id)
        a = analysis.analysis_config_from_store(self.store, analysis_id) if analysis_id else None
        shear = a.shear if a else physics.ShearConfig()
        dens = a.density if a else physics.DensityConfig()
        raw = self.store.read_raw(pid, start or (a.start if a else None), end or (a.end if a else None))
        if not len(raw):
            return pd.DataFrame(columns=["time", "speed_m_s", "rho_kg_m3", "pd_w_m2"])
        hr = physics.convert_to_height(raw, height_m, shear, dens)
        out = pd.DataFrame({"time": raw["time"], "speed_m_s": hr.speed, "rho_kg_m3": hr.rho,
                            "pd_w_m2": physics.power_density(hr.rho, hr.speed)})
        if include_raw:
            out = pd.concat([out, raw.drop(columns=["time"]).add_prefix("raw_")], axis=1)
        out.attrs["height_info"] = hr.info
        out.attrs["point_id"] = pid
        out.attrs["dataset_ids"] = self.store.point_dataset_ids(pid)
        return out

    def monthly(self, analysis_id, location_id, height_m) -> pd.DataFrame:
        return self.store.q("SELECT * FROM era5_monthly WHERE analysis_id=? AND point_id=? AND height_m=? ORDER BY year, month",
                            [analysis_id, self.resolve_point(location_id), float(height_m)])

    def low_wind_events(self, location_id, height_m, threshold_m_s, analysis_id=None) -> pd.DataFrame:
        from .events import low_wind_events

        ts = self.get_wind_timeseries(location_id, height_m, analysis_id)
        return low_wind_events(pd.to_datetime(ts["time"]).to_numpy(), ts["speed_m_s"].to_numpy(), threshold_m_s)

    def power_curve_metrics(self, location_id, height_m, power_curve: pd.DataFrame, analysis_id=None,
                            target_kw: float | None = None, rated_kw: float | None = None) -> dict:
        """GENERATOR-ONLY metrics from a user-supplied power curve (columns speed_m_s, power_kw).

        Linear interpolation, zero outside the curve. This is NOT delivered-power reliability: no storage,
        dispatch, losses, availability, or air-density correction of the curve are included.
        """
        ts = self.get_wind_timeseries(location_id, height_m, analysis_id)
        v = ts["speed_m_s"].to_numpy()
        pc = power_curve.sort_values("speed_m_s")
        p = np.interp(v, pc["speed_m_s"], pc["power_kw"], left=0.0, right=0.0)
        p[~np.isfinite(v)] = np.nan
        rated = rated_kw or float(pc["power_kw"].max())
        out = {"mean_power_kw": float(np.nanmean(p)), "capacity_factor": float(np.nanmean(p) / rated),
               "energy_mwh_per_year": float(np.nanmean(p) * 8760 / 1000), "rated_kw": rated,
               "note": "generator-only; excludes storage, dispatch, losses and availability"}
        if target_kw is not None:
            out["frac_hours_generator_ge_target"] = float(np.nanmean(p >= target_kw))
        return out

    # ------------------------------------------------------------ export
    def export(self, df: pd.DataFrame, path: str):
        path = str(path)
        if path.endswith(".parquet"):
            df.to_parquet(path, index=False)
        elif path.endswith(".xlsx"):
            df.to_excel(path, index=False)
        else:
            df.to_csv(path, index=False)
        return path

    def close(self):
        self.store.close()
