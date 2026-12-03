"""
values.py - Read and write values.json, the one file of values shared between the modules
==========================================================================================

Every module (wind/, turbine/, kite/, battery/) runs on its own. Modules never import each
other: they only exchange values through values.json.

    from values import get, put
    D = get('turbine', 'rotor_diameter')            # the value only (number, text or list)
    put('turbine', rotor_diameter=(21.0, 'm'),      # name=(value, unit); writes only the
                   mean_power=(30.2, 'kW'))         # 'turbine' section and dates it

    python values.py                                # prints every value

Rules
    - A module writes only its own section. 'system' holds the team-wide inputs and is
      edited by hand, after agreeing on the change in the team.
    - Commit values.json together with the code change that produced the values.
"""

import json
from datetime import date
from pathlib import Path

FILE = Path(__file__).resolve().parent / 'values.json'


def load():
    """All sections as one dict: {section: {name: {'value': ..., 'unit': ...}}}."""
    with open(FILE, encoding='utf-8') as f:
        return json.load(f)


def get(section, name):
    """Value of one entry. Raises an error if no module has computed it yet."""
    entry = load()[section][name]
    if entry['value'] is None:
        raise ValueError(f"{section}.{name} has no value yet: run {section}/run.py first")
    return entry['value']


def put(section, **entries):
    """Write entries name=(value, unit) into one section and stamp it with today's date."""
    data = load()
    block = data.setdefault(section, {})
    for name, (value, unit) in entries.items():
        block[name] = {'value': _plain(value), 'unit': unit}
    block['updated'] = {'value': date.today().isoformat(), 'unit': '-'}
    _save(data)


def _plain(value):
    """numpy numbers and arrays -> plain floats and lists, so json can write them."""
    return value.tolist() if hasattr(value, 'tolist') else value


def _save(data):
    """One value per line, so a changed value is one changed line in git (easy merges)."""
    sections = []
    for section, block in data.items():
        rows = [f'    {json.dumps(name)}: {json.dumps(entry)}' for name, entry in block.items()]
        sections.append(f'  {json.dumps(section)}: {{\n' + ',\n'.join(rows) + '\n  }')
    FILE.write_text('{\n' + ',\n'.join(sections) + '\n}\n', encoding='utf-8')


if __name__ == '__main__':
    for section, block in load().items():
        print(f'\n[{section}]')
        for name, e in block.items():
            v = e['value']
            v = f'list of {len(v)}' if isinstance(v, list) else v
            print(f'  {name:<22} {str(v):>14}  {e["unit"]}')
