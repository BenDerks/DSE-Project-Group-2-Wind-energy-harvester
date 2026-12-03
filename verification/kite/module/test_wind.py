"""
Module test of kite/wind as a whole: the class distributions the kite model is sized with.

M1 distributions sum to 1, each class's mean wind lies inside its class, every point counted
"""

import numpy as np
import pytest

from kite import wind


def test_class_tables_sum_to_one(wind_data):
    """
    Every class at every data height: the bins 0-35 m/s hold all probability but the tail above
    35 m/s, which must stay below 0.1% (it is far above the 25 m/s cut-out anyway).
    """
    _, dist = wind_data
    for c, table in dist.items():
        s = table.sum(axis=1)
        assert np.all((s <= 1 + 1e-9) & (s >= 0.999)), f'class {c}: {s}'


def test_class_mean_wind_inside_its_class(wind_data):
    """
    Classes are made from each point's mean wind at 225 m; the class distribution at 225 m is
    the mixture of the points' Weibull fits. Its mean must therefore lie inside the class
    edges, give or take the 1 m/s binning and the Weibull fits (0.15 m/s).
    """
    _, dist = wind_data
    edges = wind.CLASS_EDGES
    for c in dist:
        vs, pj = wind.wind_bins(dist, c, wind.CLASS_HEIGHT)
        mean = float(np.dot(vs, pj))
        assert edges[c - 1] - 0.15 <= mean <= edges[c] + 0.15, f'class {c}: {mean:.2f} m/s'


def test_classes_cover_all_points(wind_data):
    df, _ = wind_data
    summary = wind.class_summary(df)
    assert int(summary['n_points'].sum()) == len(df)
    assert summary['share_points_pct'].sum() == pytest.approx(100.0)
