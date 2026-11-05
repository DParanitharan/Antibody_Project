"""Feature blocks, one module per block of the four-block feature design.

Each block module builds only its own columns and asserts nothing about the
others. :mod:`abbind.features.assemble` is the single place that combines them
into a named feature space.
"""
