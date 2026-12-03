"""
S2 Kite model against van der Vlugt et al. (2019): two measured pumping cycles of the TU Delft
20 kW system and the published model results of the same cycles (vdv2019.py).

    model_as_used : the kite model's own phase functions with ONE wind speed (as in the sizing)
    replica       : the paper's set-up (force-controlled phases, log wind profile) with the
                    kite model's force balance state()

Acceptance: within 15% of the published model (verification: same model type) and within 20%
of the measurement (validation: the quasi-steady model leaves out dynamics). Dec 2026 results:
cycle power -9/-10% against the model, +16/+5% against the measurement.
"""

import pytest

from verification.kite.subsystem import vdv2019 as vdv

pytestmark = pytest.mark.slow

TOL = {'model': 0.15, 'experiment': 0.20}


@pytest.fixture(scope='module')
def runs():
    return {name: dict(as_used=vdv.kite_model_as_used(name), replica=vdv.replica(name))
            for name in vdv.CASES}


@pytest.mark.parametrize('name', ['moderate', 'strong'])
@pytest.mark.parametrize('source', ['model', 'experiment'])
@pytest.mark.parametrize('run', ['as_used', 'replica'])
@pytest.mark.parametrize('quantity', ['P_c', 'P_o', 'P_i', 't_c'])
def test_phase_values(runs, name, source, run, quantity):
    """Cycle, reel-out and reel-in power and cycle time of one measured cycle."""
    ref = vdv.PUBLISHED[name][source][quantity]
    assert runs[name][run][quantity] == pytest.approx(ref, rel=TOL[source])
