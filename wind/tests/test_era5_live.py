"""Optional live test against real ERA5 (ARCO). Skipped unless WINDRES_LIVE=1 and a CDS key is set.
Transfers real data (a few MB). Run: WINDRES_LIVE=1 CDSAPI_KEY=... python -m pytest tests/test_era5_live.py -s"""
import os

import numpy as np
import pytest

from windres.sources.era5 import ArcoBackend, cds_api_key

pytestmark = pytest.mark.skipif(not (os.environ.get("WINDRES_LIVE") == "1" and cds_api_key()),
                                reason="live ERA5 test disabled (set WINDRES_LIVE=1 and CDSAPI_KEY)")


def test_arco_one_point_one_week():
    b = ArcoBackend()
    pid = "e5_569_0740"  # 52.25N, 5.00E
    out = b.fetch([pid], "2020-01-01", "2020-01-07")[pid]
    assert len(out) == 7 * 24
    v100 = np.hypot(out.u100, out.v100)
    assert 0 < v100.mean() < 40 and out.t2m.between(200, 330).all() and out.sp.between(5e4, 1.1e5).all()
