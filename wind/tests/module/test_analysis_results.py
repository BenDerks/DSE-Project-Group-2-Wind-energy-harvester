# Module tests of windres/analysis.py, config.py, storage.py and results.py (offline).
import numpy as np
import pandas as pd
import pytest

from windres import analysis, results
from windres.config import AnalysisConfig, DensityConfig
from windres.storage import RAW_COLUMNS, Store, read_raw_dir

def test_era5_guard(cfg):
    store = Store(cfg.db_path)
    cfg.era5.max_points_without_confirm = 1
    with pytest.raises(PermissionError):
        analysis.ingest_era5(store, cfg, ["e5_569_0736", "e5_569_0737"])
    store.close()



def test_analysis_id_changes_with_settings(cfg):
    a1 = cfg.analysis.analysis_id()
    cfg.analysis.low_wind_threshold_m_s = 3.0
    assert cfg.analysis.analysis_id() != a1
    cfg.analysis.low_wind_threshold_m_s = 4.0
    cfg.analysis.heights_m = [100]  # heights are row keys, not method settings
    assert cfg.analysis.analysis_id() == a1



@pytest.mark.parametrize("workers,expected", [(1, 1), (3, 3), (0, None)])
def test_worker_count(cfg, workers, expected):
    cfg.compute.workers = workers
    n = analysis.n_workers(cfg)
    assert n == expected if expected else n >= 1



def test_utc_normalisation(store):
    t = pd.date_range("2022-01-01 01:00", periods=3, freq="1h", tz="Europe/Amsterdam")
    df = pd.DataFrame({"time": t, **{c: 1.0 for c in RAW_COLUMNS[1:]}})
    store.write_point_year("e5_569_0736", 2022, df, "X", "test", 3)
    assert read_raw_dir(store.root, "e5_569_0736")["time"].iloc[0] == pd.Timestamp("2022-01-01 00:00")



def _raw(speeds_100):
    t = pd.date_range("2024-01-01", periods=len(speeds_100), freq="1h")
    v = np.asarray(speeds_100, float)
    return pd.DataFrame({"time": t, "u10": 0.8 * v, "v10": 0.0, "u100": v, "v100": 0.0, "t2m": 288.0, "sp": 101325.0})



def test_cutin_point_spells():
    # hours: 5 at 7, 10 at 3, 1 at 6, 3 at 2, 25 at 8, 4 at 1
    v = [7] * 5 + [3] * 10 + [6.0] + [2] * 3 + [8] * 25 + [1] * 4
    a = AnalysisConfig(density=DensityConfig(method="era5_dry_hydrostatic"))
    r = results.cutin_point(_raw(v), [100, 200], a, "2024-01-01", "2024-01-02", 6.0)
    assert r["h100_valid_hours"] == 48 and r["h100_hours_ge_cutin"] == 31
    assert r["h100_share_ge_cutin_pct"] == pytest.approx(100 * 31 / 48)
    assert (r["h100_longest_below_h"], r["h100_second_longest_below_h"], r["h100_third_longest_below_h"]) == (10, 4, 3)
    assert r["h100_longest_below_start"] == "2024-01-01 05:00" and r["h100_longest_below_end"] == "2024-01-01 14:00"
    assert r["h100_longest_below_censored"] is False
    assert r["h100_n_spells_below"] == 3 and r["h100_n_spells_below_ge_24h"] == 0
    assert r["h100_mean_spell_below_h"] == pytest.approx(17 / 3)
    assert "h200_share_ge_cutin_pct" in r



def test_cutin_point_gap_splits_spell_and_censoring():
    v = [3.0] * 30 + [9.0] * 18
    v[10] = np.nan  # a missing hour splits the calm spell
    a = AnalysisConfig(density=DensityConfig(method="era5_dry_hydrostatic"))
    r = results.cutin_point(_raw(v), [100], a, "2024-01-01", "2024-01-02", 6.0)
    assert r["h100_valid_hours"] == 47
    assert (r["h100_longest_below_h"], r["h100_second_longest_below_h"]) == (19, 10)
    assert r["h100_longest_below_censored"] is True  # starts right after the gap
