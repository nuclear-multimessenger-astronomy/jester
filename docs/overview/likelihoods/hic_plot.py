"""
Plot the pressure constraint from the ASY-EOS heavy-ion collision experiment.

At each density the pressure follows a skew-normal distribution, tabulated in the file used by
HICLikelihood. The lower panel shows the sensitivity C(n) of the experiment, which weights the
densities in the likelihood. Data from Huth et al. (2022) as used by Koehn et al. (2025).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import skewnorm

import jesterTOV

plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Computer Modern"],
    }
)

DATA_FILE = (
    Path(jesterTOV.__file__).parent / "inference" / "data" / "koehn2024" / "hic.npz"
)
NSAT = 0.16
COLOR = "#0173b2"

data = np.load(DATA_FILE)
n = data["n"] / NSAT
dist = skewnorm(data["alpha"], loc=data["xi"], scale=data["omega"])
sensitivity = np.exp(data["log_sensitivity"])

fig, (ax, ax_c) = plt.subplots(
    2,
    1,
    figsize=(6.0, 5.5),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08},
)
ax.fill_between(
    n, dist.ppf(0.025), dist.ppf(0.975), color=COLOR, alpha=0.2, lw=0, label=r"$95\%$"
)
ax.fill_between(
    n, dist.ppf(0.16), dist.ppf(0.84), color=COLOR, alpha=0.45, lw=0, label=r"$68\%$"
)
ax.plot(n, dist.median(), color="white", lw=1.5)
ax.set_ylabel(r"$p$ [MeV fm$^{-3}$]", fontsize=14)
ax.set_yscale("log")
ax.legend(loc="upper left", fontsize=12)

ax_c.plot(n, sensitivity / sensitivity.max(), color="black", lw=1.5)
ax_c.set_ylabel(r"$C(n)$", fontsize=14)
ax_c.set_xlabel(r"$n$ [$n_{\rm sat}$]", fontsize=14)
ax_c.set_ylim(0, 1.1)
for a in (ax, ax_c):
    a.tick_params(labelsize=12)
ax_c.set_xlim(n.min(), n.max())
fig.align_ylabels()
