"""
Plot the pQCD and pQCD* likelihoods in the energy density-pressure plane at a fixed matching density.

Left: the conservative pQCD likelihood of PQCDLikelihood, i.e., the weighted fraction of the MiHO draws
(n_H, p_H) at mu_H = 2.6 GeV for which a causal and stable connection exists. Right: the density of the
Gaussian-process ensemble of Komoltsev et al. (2024) used by PQCDStarLikelihood. Both are shown at the
matching density n_L = 5 n_sat, as tabulated in the data files of Koehn et al. (2025).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.interpolate import RegularGridInterpolator

import jesterTOV

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
    }
)

DATA_DIR = Path(jesterTOV.__file__).parent / "inference" / "data" / "koehn2024"
NSAT = 0.16
N_L = 5 * NSAT  # matching density in fm^-3
N_DRAWS = 5000  # subset of MiHO draws, enough for a smooth figure
CMAP = sns.color_palette("crest", as_cmap=True)

eps = np.linspace(0.4, 2.0, 160)  # GeV fm^-3
p = np.linspace(0.0, 1.0, 120)  # GeV fm^-3
E, P = np.meshgrid(eps, p, indexing="ij")

# pQCD: fraction of draws with Delta p_min < p_H - p_L < Delta p_max
miho = np.load(DATA_DIR / "pqcd_miho.npz")
mu_H = float(miho["mu_H"])
n_H, p_H, weight = (miho[k][:N_DRAWS] for k in ("n_H", "p_H", "weight"))
mu_L = (E + P) / N_L
pqcd = np.zeros_like(E)
for nh, ph, w in zip(n_H, p_H, weight):
    delta_p = ph - P
    delta_min = 0.5 * (mu_H**2 / mu_L - mu_L) * N_L
    delta_max = 0.5 * (mu_H - mu_L**2 / mu_H) * nh
    allowed = (delta_min < delta_p) & (delta_p < delta_max) & (N_L < nh * mu_L / mu_H)
    pqcd += w * allowed
pqcd /= N_DRAWS

# pQCD*: whitened KDE of the GP ensemble at the node n = N_L
star = np.load(DATA_DIR / "pqcd_star.npz")
node = int(np.argmin(np.abs(star["n"] - N_L)))
mean = star["mean"][node]
l11, l21, l22 = star["chol"][node]
z1 = (E - mean[0]) / l11
z2 = (P - mean[1] - l21 * z1) / l22
interp = RegularGridInterpolator(
    (star["z"], star["z"]),
    star["log_density"][node],
    bounds_error=False,
    fill_value=-500.0,
)
pqcd_star = np.exp(interp(np.stack([z1, z2], axis=-1)) - np.log(l11 * l22))

fig, axes = plt.subplots(
    1, 2, figsize=(10.0, 4.2), sharey=True, gridspec_kw={"wspace": 0.08}
)
meshes = []
for ax, values, title in zip(axes, (pqcd, pqcd_star), (r"pQCD", r"pQCD$*$")):
    mesh = ax.pcolormesh(
        E, P, values / values.max(), cmap=CMAP, shading="auto", vmin=0, vmax=1
    )
    meshes.append(mesh)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(r"$\epsilon_L$ [GeV fm$^{-3}$]", fontsize=14)
    ax.tick_params(labelsize=12)
axes[0].set_ylabel(r"$p_L$ [GeV fm$^{-3}$]", fontsize=14)
cbar = fig.colorbar(meshes[-1], ax=axes, pad=0.02)
cbar.set_label(r"$\mathcal{L}$ (normalized to its maximum)", fontsize=13)
