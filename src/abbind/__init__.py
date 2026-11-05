"""Antibody-antigen binding-affinity change prediction and within-complex variant ranking.

The package holds all logic. ``scripts/`` contains thin command-line entry
points that parse arguments and call into here; ``tests/`` imports from here
directly. Nothing in this package reads a hardcoded absolute path: every path
is derived from the repository-relative constants in :mod:`abbind.paths`
(Engineering Principles §18).
"""
