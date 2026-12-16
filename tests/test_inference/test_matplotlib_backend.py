"""Tests for running jester from a notebook whose plotting backend it lacks.

Google Colab exports ``MPLBACKEND=module://matplotlib_inline.backend_inline``,
which ``!run_jester_inference`` inherits although ``matplotlib_inline`` is not
installed in jester's own virtual environment.
"""

import os
import subprocess
import sys

import pytest


def backend_after_import(module: str, mplbackend: str, prelude: str = "") -> str:
    """Backend that draws a figure in a fresh process, after importing ``module``."""
    script = (
        f"{prelude}\n"
        f"import {module}\n"
        "import matplotlib.pyplot as plt\n"
        "plt.close(plt.figure())\n"
        "print(plt.get_backend())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, "MPLBACKEND": mplbackend},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1].lower()


@pytest.mark.parametrize(
    "module",
    [
        "jesterTOV.inference.run_inference",
        "jesterTOV.inference.postprocessing.postprocessing",
    ],
)
def test_colab_backend_missing_from_the_environment(module: str) -> None:
    # A None entry in sys.modules makes the import fail, as if not installed.
    prelude = "import sys; sys.modules['matplotlib_inline'] = None"
    backend = "module://matplotlib_inline.backend_inline"
    assert backend_after_import(module, backend, prelude) == "agg"


@pytest.mark.parametrize(
    "requested, expected",
    [
        ("module://jester_no_such_package.backend", "agg"),
        # Backends that can be imported are left alone
        ("module://matplotlib.backends.backend_svg", "backend_svg"),
        ("pdf", "pdf"),
    ],
)
def test_only_missing_backends_are_replaced(requested: str, expected: str) -> None:
    assert backend_after_import("jesterTOV.inference", requested).endswith(expected)


def test_typo_in_an_installed_package_is_not_hidden() -> None:
    with pytest.raises(AssertionError, match="No module named"):
        backend_after_import("jesterTOV.inference", "module://matplotlib.no_such")
