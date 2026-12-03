"""
System tests: the codes together, through values.json.

Y1 format of values.json   Y3 interfaces (power curves, mean power)
Y4 volume budget           Y5 every code uses the same wind data file
A check that needs values a code has not written yet is skipped, not failed.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from values import FILE, load

ROOT = FILE.parent
SECTIONS = ('system', 'wind', 'turbine', 'kite', 'battery')
POWER_CODES = ('turbine', 'kite')


def value(section, name):
    """Value of one entry, or skip the test if it is not computed yet."""
    v = load()[section].get(name, {}).get('value')
    if v is None:
        pytest.skip(f'{section}.{name} not in values.json yet')
    return v


# ---- Y1 format ---------------------------------------------------------------------------------
def test_values_json_is_valid_json():
    json.loads(FILE.read_text(encoding='utf-8'))


def test_all_sections_present():
    assert set(SECTIONS) <= set(load())


def test_every_entry_has_value_and_unit():
    for section, block in load().items():
        for name, entry in block.items():
            assert set(entry) == {'value', 'unit'}, f'{section}.{name}'
            assert isinstance(entry['unit'], str) and entry['unit'], f'{section}.{name}: no unit'


def test_system_inputs_filled_in():
    for name in ('target_power', 'design_wind_speed', 'container_volume', 'volume_margin'):
        assert load()['system'][name]['value'] is not None, name


# ---- Y3 interfaces -----------------------------------------------------------------------------
@pytest.mark.parametrize('code', POWER_CODES)
def test_power_curve_interface(code):
    """Wind speeds rising, one power per wind speed, no negative power, in kW and m/s."""
    v, P = np.array(value(code, 'power_curve_v')), np.array(value(code, 'power_curve_P'))
    blk = load()[code]
    assert blk['power_curve_v']['unit'] == 'm/s' and blk['power_curve_P']['unit'] == 'kW'
    assert len(v) == len(P) and np.all(np.diff(v) > 0)
    assert np.all(P >= 0)


@pytest.mark.parametrize('code', POWER_CODES)
def test_mean_power_meets_target(code):
    """The code's mean power reaches the system target (1% numerical tolerance)."""
    assert value(code, 'mean_power') >= 0.99 * value('system', 'target_power')


@pytest.mark.parametrize('code', POWER_CODES)
def test_rated_power_above_mean(code):
    assert value(code, 'rated_power') >= value(code, 'mean_power')


# ---- Y4 volume budget --------------------------------------------------------------------------
@pytest.mark.parametrize('code', POWER_CODES)
def test_fits_in_container(code):
    """Packed harvester + battery fit in the container minus the margin."""
    usable = value('system', 'container_volume') * (1 - value('system', 'volume_margin'))
    assert value(code, 'packed_volume') + value('battery', 'volume') <= usable


# ---- Y5 same wind data -------------------------------------------------------------------------
def test_wind_data_file_exists():
    assert (ROOT / value('wind', 'data_file')).is_file()


def test_kite_uses_the_shared_wind_data():
    from kite import wind
    assert Path(wind.DATA_FILE).resolve() == (ROOT / value('wind', 'data_file')).resolve()
