"""Persistent storage: DuckDB catalogue + partitioned Parquet time series.

Layout under <db_path>/:
    catalog.duckdb                        metadata, screening results, derived statistics, jobs
    raw/gwa/<ISO3>/<layer>_<h>m.tif       cached GWA GeoTIFFs (source cache)
    timeseries/era5/<point_id>/<year>.parquet   raw ERA5 hourly series, ONE copy per ERA5 grid point
    exports/                              user exports

Why this split: hourly series are large, append-mostly and read per point -> columnar files;
metadata/statistics are small and queried by attribute/geography -> SQL catalogue.
DuckDB can also query the Parquet files directly (see docs/USER_GUIDE.md).
"""
from __future__ import annotations

import hashlib
import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

from .version import SCHEMA_VERSION, __version__

RAW_COLUMNS = ["time", "u10", "v10", "u100", "v100", "t2m", "d2m", "sp", "blh"]

MIGRATIONS: dict[int, list[str]] = {
    1: [
        """CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR)""",
        """CREATE TABLE IF NOT EXISTS datasets (
            dataset_id VARCHAR PRIMARY KEY, name VARCHAR, version VARCHAR, provider VARCHAR,
            access_url VARCHAR, licence VARCHAR, attribution VARCHAR, is_synthetic BOOLEAN,
            notes VARCHAR, registered_utc TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS gwa_files (
            iso3 VARCHAR, layer VARCHAR, height_m INTEGER, path VARCHAR, source_url VARCHAR,
            resolved_url VARCHAR, gwa_version VARCHAR, sha256 VARCHAR, crs_declared VARCHAR,
            crs_used VARCHAR, res_deg DOUBLE, west DOUBLE, south DOUBLE, east DOUBLE, north DOUBLE,
            retrieved_utc TIMESTAMP, status VARCHAR, message VARCHAR,
            PRIMARY KEY (iso3, layer, height_m))""",
        """CREATE TABLE IF NOT EXISTS screening_runs (
            screening_id VARCHAR PRIMARY KEY, region VARCHAR, criteria_json VARCHAR,
            gwa_height_m INTEGER, created_utc TIMESTAMP, n_cells INTEGER, n_candidate_cells INTEGER)""",
        """CREATE TABLE IF NOT EXISTS screening_cells (
            screening_id VARCHAR, cell_id VARCHAR, lat DOUBLE, lon DOUBLE,
            west DOUBLE, south DOUBLE, east DOUBLE, north DOUBLE, countries VARCHAR,
            n_gwa_pixels INTEGER, n_pass INTEGER, pass_fraction DOUBLE, pass_area_km2 DOUBLE,
            gwa_ws_mean_all DOUBLE, gwa_ws_mean_pass DOUBLE, gwa_ws_max DOUBLE, gwa_pd_mean_pass DOUBLE,
            centroid_lat DOUBLE, centroid_lon DOUBLE, rep_location_id VARCHAR,
            PRIMARY KEY (screening_id, cell_id))""",
        """CREATE TABLE IF NOT EXISTS locations (
            location_id VARCHAR PRIMARY KEY, kind VARCHAR, lat DOUBLE, lon DOUBLE, crs VARCHAR,
            source_grid VARCHAR, source_res_deg DOUBLE, iso3 VARCHAR, created_utc TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS gwa_point_values (
            location_id VARCHAR, layer VARCHAR, height_m INTEGER, value DOUBLE, gwa_version VARCHAR,
            PRIMARY KEY (location_id, layer, height_m))""",
        """CREATE TABLE IF NOT EXISTS location_era5_link (
            location_id VARCHAR, point_id VARCHAR, method VARCHAR, distance_km DOUBLE,
            PRIMARY KEY (location_id, point_id))""",
        """CREATE TABLE IF NOT EXISTS era5_points (
            point_id VARCHAR PRIMARY KEY, lat DOUBLE, lon DOUBLE, grid VARCHAR, created_utc TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS era5_point_years (
            point_id VARCHAR, year INTEGER, status VARCHAR, n_samples INTEGER, n_expected INTEGER,
            dataset_id VARCHAR, backend VARCHAR, path VARCHAR, retrieved_utc TIMESTAMP, message VARCHAR,
            PRIMARY KEY (point_id, year))""",
        """CREATE TABLE IF NOT EXISTS analyses (
            analysis_id VARCHAR PRIMARY KEY, label VARCHAR, settings_json VARCHAR,
            software_version VARCHAR, created_utc TIMESTAMP)""",
        """CREATE TABLE IF NOT EXISTS era5_stats (
            analysis_id VARCHAR, point_id VARCHAR, height_m DOUBLE, period VARCHAR,
            dataset_id VARCHAR, stats_json VARCHAR,
            mean_speed_m_s DOUBLE, mean_pd_w_m2 DOUBLE, weibull_A DOUBLE, weibull_k DOUBLE,
            coverage DOUBLE, n_valid INTEGER, frac_below_threshold DOUBLE, max_low_event_h DOUBLE,
            p10_speed DOUBLE, p50_speed DOUBLE, extrapolated BOOLEAN, height_method VARCHAR,
            computed_utc TIMESTAMP,
            PRIMARY KEY (analysis_id, point_id, height_m, period))""",
        """CREATE TABLE IF NOT EXISTS era5_monthly (
            analysis_id VARCHAR, point_id VARCHAR, height_m DOUBLE, year INTEGER, month INTEGER,
            mean_speed_m_s DOUBLE, mean_pd_w_m2 DOUBLE, coverage DOUBLE,
            PRIMARY KEY (analysis_id, point_id, height_m, year, month))""",
        """CREATE TABLE IF NOT EXISTS lowwind_cache (
            analysis_id VARCHAR, point_id VARCHAR, height_m DOUBLE, period VARCHAR, threshold DOUBLE,
            stats_json VARCHAR, PRIMARY KEY (analysis_id, point_id, height_m, period, threshold))""",
        """CREATE TABLE IF NOT EXISTS jobs (
            job_id VARCHAR PRIMARY KEY, kind VARCHAR, params_json VARCHAR, status VARCHAR,
            progress DOUBLE, message VARCHAR, created_utc TIMESTAMP, finished_utc TIMESTAMP)""",
    ],
    2: [  # population / land filter (screening.py, sources/population.py)
        "ALTER TABLE screening_cells ADD COLUMN IF NOT EXISTS population DOUBLE",
        "ALTER TABLE screening_cells ADD COLUMN IF NOT EXISTS land_area_km2 DOUBLE",
        "ALTER TABLE screening_cells ADD COLUMN IF NOT EXISTS pop_density_per_km2 DOUBLE",
        "ALTER TABLE screening_cells ADD COLUMN IF NOT EXISTS excluded VARCHAR",
    ],
}


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Store:
    def __init__(self, root: str | Path, read_only: bool = False):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        for sub in ("raw/gwa", "timeseries/era5", "exports"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.con = duckdb.connect(str(self.root / "catalog.duckdb"), read_only=read_only)
        if not read_only:
            self.migrate()

    # ---------- schema ----------
    def migrate(self):
        with self._lock:
            self.con.execute("CREATE TABLE IF NOT EXISTS meta (key VARCHAR PRIMARY KEY, value VARCHAR)")
            row = self.con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            cur = int(row[0]) if row else 0
            for v in sorted(MIGRATIONS):
                if v > cur:
                    for sql in MIGRATIONS[v]:
                        self.con.execute(sql)
                    self.set_meta("schema_version", str(v))
            self.set_meta("software_version", __version__)
            if not self.get_meta("created_utc"):
                self.set_meta("created_utc", utcnow().isoformat())
            assert int(self.get_meta("schema_version")) == SCHEMA_VERSION

    def set_meta(self, k, v):
        with self._lock:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", [k, v])

    def get_meta(self, k):
        r = self.con.cursor().execute("SELECT value FROM meta WHERE key=?", [k]).fetchone()
        return r[0] if r else None

    # ---------- generic helpers ----------
    def q(self, sql: str, params=None) -> pd.DataFrame:
        with self._lock:
            return self.con.execute(sql, params or []).df()

    def execute(self, sql: str, params=None):
        with self._lock:
            return self.con.execute(sql, params or [])

    def upsert_df(self, table: str, df: pd.DataFrame):
        if df is None or len(df) == 0:
            return
        with self._lock:
            self.con.register("_tmp_up", df)
            cols = ",".join(f'"{c}"' for c in df.columns)
            self.con.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM _tmp_up")
            self.con.unregister("_tmp_up")

    def register_dataset(self, **kw):
        kw.setdefault("registered_utc", utcnow())
        self.upsert_df("datasets", pd.DataFrame([kw]))

    # ---------- ERA5 raw time series ----------
    def ts_path(self, point_id: str, year: int) -> Path:
        return self.root / "timeseries" / "era5" / point_id / f"{year}.parquet"

    def write_point_year(self, point_id: str, year: int, df: pd.DataFrame, dataset_id: str, backend: str, n_expected: int):
        p = self.ts_path(point_id, year)
        p.parent.mkdir(parents=True, exist_ok=True)
        df = df.copy()
        for c in RAW_COLUMNS:
            if c not in df.columns:
                df[c] = float("nan")
        df = df[RAW_COLUMNS]
        df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None)  # stored as naive UTC
        for c in RAW_COLUMNS[1:]:
            df[c] = df[c].astype("float32")
        tmp = p.with_suffix(".tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(p)  # atomic: interrupted writes never leave a half file
        n_valid = int(df[["u10", "v10", "u100", "v100"]].notna().all(axis=1).sum())
        status = "ok" if n_valid >= 0.99 * n_expected else ("partial" if n_valid > 0 else "insufficient")
        self.upsert_df(
            "era5_point_years",
            pd.DataFrame([dict(point_id=point_id, year=year, status=status, n_samples=n_valid, n_expected=n_expected,
                               dataset_id=dataset_id, backend=backend, path=str(p.relative_to(self.root)),
                               retrieved_utc=utcnow(), message="")]),
        )

    def mark_point_year(self, point_id, year, status, message, backend="", dataset_id=""):
        self.upsert_df("era5_point_years", pd.DataFrame([dict(point_id=point_id, year=year, status=status, n_samples=0,
                       n_expected=0, dataset_id=dataset_id, backend=backend, path="", retrieved_utc=utcnow(), message=message[:500])]))

    def read_raw(self, point_id: str, start=None, end=None) -> pd.DataFrame:
        return read_raw_dir(self.root, point_id, start, end)

    def point_dataset_ids(self, point_id: str) -> list[str]:
        r = self.q("SELECT DISTINCT dataset_id FROM era5_point_years WHERE point_id=? AND status IN ('ok','partial')", [point_id])
        return r["dataset_id"].tolist()

    # ---------- integrity ----------
    def check_integrity(self) -> list[str]:
        problems = []
        rows = self.q("SELECT point_id, year, path, n_samples FROM era5_point_years WHERE status IN ('ok','partial')")
        for r in rows.itertuples():
            p = self.root / r.path
            if not p.exists():
                problems.append(f"missing file for {r.point_id}/{r.year}: {p}")
        orphans = self.q("SELECT l.location_id FROM location_era5_link l LEFT JOIN locations x USING(location_id) WHERE x.location_id IS NULL")
        problems += [f"orphan link {x}" for x in orphans["location_id"]]
        for r in self.q("SELECT iso3, layer, height_m, path, sha256 FROM gwa_files WHERE status='ok'").itertuples():
            p = self.root / r.path
            if not p.exists():
                problems.append(f"missing GWA file {p}")
        return problems

    def close(self):
        self.con.close()


def read_raw_dir(root, point_id: str, start=None, end=None) -> pd.DataFrame:
    """Raw ERA5 rows of one point from its Parquet files (no database access, safe in worker processes)."""
    d = Path(root) / "timeseries" / "era5" / point_id
    files = sorted(d.glob("*.parquet")) if d.exists() else []
    if start is not None or end is not None:
        y0 = pd.Timestamp(start).year if start else -9999
        y1 = pd.Timestamp(end).year if end else 9999
        files = [f for f in files if y0 <= int(f.stem) <= y1]
    if not files:
        return pd.DataFrame(columns=RAW_COLUMNS)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values("time")
    df = df.drop_duplicates("time")
    if start is not None:
        df = df[df["time"] >= pd.Timestamp(start)]
    if end is not None:
        df = df[df["time"] <= pd.Timestamp(end) + pd.Timedelta(hours=23)]
    return df.reset_index(drop=True)


def to_json(d: dict) -> str:
    def conv(o):
        if hasattr(o, "item"):
            return o.item()
        return str(o)

    return json.dumps(d, default=conv, allow_nan=True)
