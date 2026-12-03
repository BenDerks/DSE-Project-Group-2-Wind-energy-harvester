"""
kite - Soft-kite module: wind input, performance model and design studies
=========================================================================

    wind/      wind classes and wind distributions at flying height, from wind_results_2024.csv
    model/     soft-kite pumping-cycle performance model; size_kite() sizes the kite
    studies/   design studies and figures (cases, cache, best design, output consistency)
    design.py  the selected design: sizing and its values in values.json
    run.py     python kite/run.py  writes values.json;  python kite/run.py studies  makes the figures

Inside the kite module: from kite import wind, model
"""
