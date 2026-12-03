"""
Plot the posteriors on (E_sym, L_sym) from PREX-II, CREX and the 208Pb dipole polarizability.

These are the tabulated densities used by REXLikelihood, mimicking Fig. 4 of Koehn et al. (2025),
arXiv:2402.04172.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import jesterTOV

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
    }
)

DATA_DIR = Path(jesterTOV.__file__).parent / "inference" / "data" / "koehn2024"
EXPERIMENTS = {
    "PREX": (r"PREX-II", "#0173b2"),
    "CREX": (r"CREX", "#d55e00"),
    "dipole": (r"$^{208}$Pb dipole", "#de8f05"),
}


def credible_levels(density: np.ndarray, cis: tuple[float, ...]) -> list[float]:
    """Density thresholds enclosing the given probability mass on a uniform grid, ascending."""
    flat = np.sort(density.ravel())[::-1]
    cumulative = np.cumsum(flat) / flat.sum()
    return sorted(
        float(flat[min(int(np.searchsorted(cumulative, ci)), flat.size - 1)])
        for ci in cis
    )


fig, ax = plt.subplots(figsize=(6.0, 4.8))
handles = []
for name, (label, color) in EXPERIMENTS.items():
    data = np.load(DATA_DIR / f"rex_{name}.npz")
    density = np.exp(data["log_density"] - data["log_density"].max())
    levels = credible_levels(density, (0.68, 0.95))
    E, L = np.meshgrid(data["E_sym"], data["L_sym"], indexing="ij")
    ax.contourf(
        E, L, density, levels=[levels[0], density.max()], colors=[color], alpha=0.15
    )
    ax.contourf(
        E, L, density, levels=[levels[1], density.max()], colors=[color], alpha=0.3
    )
    ax.contour(E, L, density, levels=levels, colors=[color], linewidths=1.5)
    handles.append(Line2D([0], [0], color=color, lw=2, label=label))

ax.set_xlabel(r"$E_{\rm sym}$ [MeV]", fontsize=14)
ax.set_ylabel(r"$L_{\rm sym}$ [MeV]", fontsize=14)
ax.set_xlim(25, 45)
ax.set_ylim(0, 200)
ax.tick_params(labelsize=12)
ax.legend(handles=handles, loc="upper left", fontsize=12)
fig.tight_layout()
