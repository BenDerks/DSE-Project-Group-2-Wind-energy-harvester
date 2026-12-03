"""
conftest.py - Shared set-up (pytest fixtures) for the kite verification tests
=============================================================================

A fixture is computed once and handed to every test that names it as an argument.
"""

import pytest

from kite import model as km
from kite import wind
from kite.studies.settings import SELECTED

# Selected design (kite/studies/settings.py) and its geometry, used by several tests
ZMIN, ZMAX, FMAX = SELECTED['zmin'], SELECTED['zmax'], SELECTED['Fmax']
S_SELECTED = 158.5          # [m2] its kite area for 30 kW (kite/design.py, Dec 2026)


@pytest.fixture(scope='session')
def wind_data():
    """Classified wind data and the class distributions: (df, dist)."""
    df = wind.assign_classes(wind.load_data())
    return df, wind.class_distributions(df)


@pytest.fixture(scope='session')
def geo():
    """geometry() of the selected design at sea level."""
    return km.geometry(ZMIN, ZMAX, FMAX, km.P)


@pytest.fixture(scope='session')
def sized():
    """The selected design sized for 30 kW (slow: a full sizing run)."""
    from kite.design import size_selected
    return size_selected()
