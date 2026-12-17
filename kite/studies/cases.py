"""
cases.py - Design cases, the cases each study needs, and the result cache
=========================================================================
"""

import hashlib
import json
import pickle
from pathlib import Path

from .. import model as km
from .. import wind as da
from .settings import (BASE, CACHE_FILE, FMAX_CLASSES, FMAX_LIMIT, FMAX_VALUES, HEIGHT_CLASSES, HEIGHT_STROKES,
                       HEIGHT_ZBAR_LIMIT, HEIGHT_ZMAX_LIMIT, HEIGHT_ZMIN, DESIGN_ZMIN, DESIGN_STROKES, KITE, LD_CLASSES, LD_VALUES, S_MAX,
                       SITE_ELEVATION, USE_SITE_ELEVATION)


# =====================================================================================
# CASES AND CACHE
# =====================================================================================
def make_case(cls, zmin=None, zmax=None, Fmax=None, P_target=None, **params):
    """
    One design case: wind class + design inputs + changes to the model parameters.

    Inputs
        cls                        : wind class number
        zmin, zmax, Fmax, P_target : [m], [m], [N], [W]; None takes the BASE value
        params                     : changes to model.P, e.g. w=2.4

    Output
        dict that fully defines the case (also the cache key). It includes the class's
        site elevation z_site, so new elevation data recomputes the case.
    """
    return dict(cls=int(cls),
                z_site=float(SITE_ELEVATION.get(int(cls), 0.0)) if USE_SITE_ELEVATION else 0.0,
                zmin=float(zmin if zmin is not None else BASE['zmin']),
                zmax=float(zmax if zmax is not None else BASE['zmax']),
                Fmax=float(Fmax if Fmax is not None else BASE['Fmax']),
                P_target=float(P_target if P_target is not None else BASE['P_target']),
                params={k: float(v) for k, v in sorted(params.items())},
                S_max=S_MAX)


def _code_tag():
    """
    Fingerprint of the model code, data code and wind data file; the cache resets when any
    of them changes.

    Code: every module in kite/model/ and kite/wind/. The data file is included because new data changes the classes without
    changing the case keys. Line endings are normalised, so CRLF (Windows) and LF
    (Linux/macOS) checkouts give the same fingerprint.
    """
    files = []
    for package in ('model', 'wind'):
        files += sorted((KITE / package).glob('*.py'), key=lambda f: f.name)
    h = hashlib.md5()
    for f in files + [Path(da.DATA_FILE)]:
        h.update(f.read_bytes().replace(b'\r\n', b'\n'))
    h.update(json.dumps(km.NUM, sort_keys=True).encode())
    return h.hexdigest()[:12]


def _key(case):
    return json.dumps(case, sort_keys=True)


def load_cache():
    if CACHE_FILE.exists():
        with open(CACHE_FILE, 'rb') as fh:
            cache = pickle.load(fh)
        if cache.get('tag') == _code_tag():
            return cache
    return dict(tag=_code_tag(), results={})


def save_cache(cache):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, 'wb') as fh:
        pickle.dump(cache, fh)


# =====================================================================================
# STUDIES: the cases each figure needs
# =====================================================================================
N_CLASSES = len(da.CLASS_NAMES)


def cases_per_class():
    """Baseline design for every wind class."""
    return [make_case(c) for c in range(1, N_CLASSES + 1)]


def height_windows():
    """All (z_min, z_max) pairs of the height study (mean altitude at most HEIGHT_ZBAR_LIMIT)."""
    return [(a, a + d) for a in HEIGHT_ZMIN for d in HEIGHT_STROKES
            if a + d / 2 <= HEIGHT_ZBAR_LIMIT]


def design_windows():
    """(z_min, z_max) pairs a design may use (z_max at most HEIGHT_ZMAX_LIMIT); selection.py."""
    return [(a, a + d) for a in DESIGN_ZMIN for d in DESIGN_STROKES if a + d <= HEIGHT_ZMAX_LIMIT]


def cases_height():
    return [make_case(c, zmin=a, zmax=b) for c in HEIGHT_CLASSES for a, b in height_windows()]


def ld_case(cls, LD):
    """Baseline case with the kite L/D set through the drag coefficient (C_L,o fixed)."""
    if abs(LD - km.P['CLo'] / km.P['CDko']) < 1e-9:
        return make_case(cls)                      # the baseline itself: shared with other studies
    return make_case(cls, CDko=km.P['CLo'] / LD)


def cases_ld():
    return [ld_case(c, LD) for c in LD_CLASSES for LD in LD_VALUES]


def cases_fmax():
    return [make_case(c, Fmax=F) for c in FMAX_CLASSES for F in FMAX_VALUES]
