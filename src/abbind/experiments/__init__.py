"""One module per experiment. Wiring only.

An experiment module selects a dataset, a rung's splitter, a feature space and
the model families, then hands them to the shared evaluation loop. New logic
belongs in the layer it concerns, never here.
"""
