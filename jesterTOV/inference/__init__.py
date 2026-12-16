"""Bayesian inference of the equation of state."""

import importlib.util
import os


def _replace_missing_matplotlib_backend() -> None:
    """Use the Agg backend if ``MPLBACKEND`` names a module that is not installed.

    Notebook kernels export ``MPLBACKEND=module://matplotlib_inline.backend_inline``
    to every command they start. On Google Colab, jester runs from its own virtual
    environment without ``matplotlib_inline``, where importing pyplot would fail.
    This has to run before the first matplotlib import, hence its place here.
    """
    backend = os.environ.get("MPLBACKEND", "")
    if not backend.startswith("module://"):
        return
    # Only look for the top-level package: find_spec imports the parents of a
    # dotted name, which could import matplotlib before the variable is fixed.
    package = backend.removeprefix("module://").partition(".")[0]
    try:
        found = importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        os.environ["MPLBACKEND"] = "agg"


_replace_missing_matplotlib_backend()
