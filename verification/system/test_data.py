"""
System test of the shared wind data (wind_results_2024.csv, from the wind resource assessment).

Y2 the file has every column the codes read, with physical values
"""

import numpy as np
import pandas as pd
import pytest

from values import FILE, load

HEIGHTS = (40, 100, 200, 300, 400)


@pytest.fixture(scope='module')
def data():
    return pd.read_csv(FILE.parent / load()['wind']['data_file']['value'])


def test_columns_present(data):
    needed = ['point_id', 'lat', 'lon', 'country', 'elevation_m', 'population_per_km2',
              'data_coverage', 'kite_site', 'turbine_site']
    for h in HEIGHTS:
        needed += [f'h{h}_mean_speed_m_s', f'h{h}_weibull_A_m_s', f'h{h}_weibull_k',
                   f'h{h}_mean_air_density_kg_m3']
    missing = [c for c in needed if c not in data.columns]
    assert not missing, missing


def test_point_ids_unique(data):
    assert data['point_id'].is_unique


@pytest.mark.parametrize('h', HEIGHTS)
def test_weibull_physical(data, h):
    """Weibull scale 0.1-30 m/s and shape 1-8 at every height, no gaps (trade-wind sites such as
    Saint Helena reach k = 5.6)."""
    A, k = data[f'h{h}_weibull_A_m_s'], data[f'h{h}_weibull_k']
    assert A.notna().all() and k.notna().all()
    assert A.between(0.1, 30).all() and k.between(1.0, 8.0).all()


@pytest.mark.parametrize('h', HEIGHTS)
def test_weibull_mean_matches_data_mean(data, h):
    """A Gamma(1 + 1/k) (Weibull mean) agrees with the data's mean speed within 5% (median)."""
    from math import gamma
    A, k = data[f'h{h}_weibull_A_m_s'], data[f'h{h}_weibull_k']
    weib = A * k.map(lambda x: gamma(1 + 1 / x))
    ratio = weib / data[f'h{h}_mean_speed_m_s']
    assert abs(np.median(ratio) - 1) < 0.05


def test_coordinates(data):
    assert data['lat'].between(-90, 90).all() and data['lon'].between(-180, 360).all()


@pytest.mark.parametrize('h', HEIGHTS)
def test_air_density_matches_elevation(data, h):
    """
    ERA5 air density within 10% of the barometric formula the kite model uses (M3:
    1.225 exp(-z / 8550 m), z = ground elevation + height); temperature makes up the rest.
    Sites go up to 5,400 m (Tibet), where the density is below 0.7 kg/m3.
    """
    z = data['elevation_m'] + h
    ratio = data[f'h{h}_mean_air_density_kg_m3'] / (1.225 * np.exp(-z / 8550))
    assert ratio.between(0.9, 1.1).all()
