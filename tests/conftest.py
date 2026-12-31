"""Shared pytest helpers.

Sage-only modules call :func:`require_sage` before importing Sage or the
corresponding package modules. In mixed modules call it inside each Sage
comparison so the numerical and combinatorial tests run in standard Python.
"""
import shutil

import pytest


def require_sage():
    """Skip the calling test unless a *usable* Sage environment is present.

    ``pytest.importorskip('sage.all')`` is not enough on its own: inside a Sage
    conda environment ``import sage.all`` raises ``FeatureNotPresentError`` --
    not ``ImportError`` -- when Singular is absent from ``PATH``, so
    ``importorskip`` lets it through and the test *fails* instead of skipping.
    That happens whenever the suite is run with the environment's bare
    ``python`` rather than the ``sage`` wrapper (which sets up ``PATH``).
    Checking for the executable first turns that into an honest skip.
    """
    if shutil.which("Singular") is None:
        pytest.skip(
            "Singular is not on PATH; run the suite via "
            "'PYTHONPATH=src sage --python -m pytest tests/' or activate the "
            "Sage conda environment before running Python",
            allow_module_level=True,
        )
    pytest.importorskip("sage.all")
