"""
Plot the tabulated mass-radius posteriors of the X-ray sources used by MRTableLikelihood.

Shows the 68% and 95% credible regions of 4U 1702-429, SAX J1808.4-3658, HESS J1731-347 and the
qLMXBs in omega Cen and 47 Tuc (X5), from the tables of Koehn et al. (2025), arXiv:2402.04172.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

import jesterTOV

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
    }
)

DATA_DIR = Path(jesterTOV.__file__).parent / "inference" / "data" / "koehn2024"
PANELS = [
    (
        "Thermonuclear bursts",
        {
            "4U_1702": (r"4U 1702$-$429", "#0173b2"),
            "SAX": (r"SAX J1808.4$-$3658", "#de8f05"),
        },
    ),
    (
        "Quiescent LMXBs",
        {"wCen": (r"$\omega$ Cen", "#029e73"), "X5": (r"X5 (47 Tuc)", "#d55e00")},
    ),
    ("Central compact object", {"J1731": (r"HESS J1731$-$347", "#cc78bc")}),
]


def credible_levels(density: np.ndarray, cis: tuple[float, ...]) -> list[float]:
    """Density thresholds enclosing the given probability mass on a uniform grid, ascending."""
    flat = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return sorted(
        float(flat[min(int(np.searchsorted(cumulative, ci)), flat.size - 1)])
        for ci in cis
    )


fig, axes = plt.subplots(
    1, 3, figsize=(12.0, 4.6), sharey=True, gridspec_kw={"wspace": 0.06}
)
for ax, (title, sources) in zip(axes, PANELS):
    handles = []
    for stem, (label, color) in sources.items():
        data = np.load(DATA_DIR / f"mr_{stem}.npz")
        values = data["values"]
        if bool(data["log_values"]):
            density = np.exp(values - values.max())
        else:
            # Measured grids are noisy, so smooth them slightly for display only.
            density = gaussian_filter(values, 1.5)
            density /= density.max()
        levels = credible_levels(density, (0.68, 0.95))
        R, M = np.meshgrid(data["radius"], data["mass"], indexing="ij")
        ax.contourf(R, M, density, levels=[levels[0], 1.0], colors=[color], alpha=0.15)
        ax.contourf(R, M, density, levels=[levels[1], 1.0], colors=[color], alpha=0.35)
        ax.contour(R, M, density, levels=levels, colors=[color], linewidths=1.2)
        handles.append(Patch(facecolor=color, alpha=0.6, label=label))
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(r"$R$ [km]", fontsize=14)
    ax.set_xlim(7.0, 16.5)
    ax.set_ylim(0.5, 2.6)
    ax.tick_params(labelsize=12)
    ax.legend(handles=handles, loc="upper left", fontsize=11, framealpha=0.8)
axes[0].set_ylabel(r"$M$ [$M_\odot$]", fontsize=14)
