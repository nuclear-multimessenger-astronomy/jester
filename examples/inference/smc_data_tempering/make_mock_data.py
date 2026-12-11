"""Make the fiducial EOS and the 100 mock mass-radius observations of these examples.

The fiducial EOS is one posterior sample of the radio-timing run (``radio/``): the sample whose
M_TOV and R_1.4 are closest to the posterior medians. It is saved as ``injection_eos.npz`` in the
format of ``postprocessing.injection_eos_path`` (geometric units, as in the result file), so the
postprocessing plots show it. Its parameters are saved as well, in ``injection_parameters.json``.

The mock observations are drawn as follows: the true masses are uniform between 1 Msun and
M_TOV - 0.1 Msun, the true radii follow from the fiducial EOS, and the observed means are the true
values plus Gaussian noise with the measurement uncertainties (0.1 Msun in mass, 0.5 km in radius,
no correlation). They are written to ``mock_observations.json`` in the format of the ``mock_mr``
likelihood.

Usage (after running ``radio/``)::

    uv run python make_mock_data.py radio/outdir/results.h5
"""

import argparse
import json
from pathlib import Path

import numpy as np

from jesterTOV.inference.result import InferenceResult

N_OBSERVATIONS = 100
STD_MASS = 0.1  # Msun
STD_RADIUS = 0.5  # km
M_MIN = 1.0  # Msun
SEED = 2026

HERE = Path(__file__).parent


def radius_at(masses: np.ndarray, radii: np.ndarray, m: float) -> float:
    """Radius at mass m on the stable branch (up to M_TOV) of one M-R curve."""
    i_tov = int(np.nanargmax(masses))
    m_stable, r_stable = masses[: i_tov + 1], radii[: i_tov + 1]
    order = np.argsort(m_stable)
    return float(np.interp(m, m_stable[order], r_stable[order]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Make the fiducial EOS and the mock M-R observations."
    )
    parser.add_argument("result", help="results.h5 of the radio-timing run")
    args = parser.parse_args()

    result = InferenceResult.load(args.result)
    post = result.posterior
    masses_all = np.asarray(post["masses_EOS"])
    radii_all = np.asarray(post["radii_EOS"])

    mtov = np.nanmax(masses_all, axis=1)
    r14 = np.array([radius_at(m, r, 1.4) for m, r in zip(masses_all, radii_all)])
    ok = np.isfinite(mtov) & np.isfinite(r14) & (mtov > 1.5)
    distance = np.full(len(mtov), np.inf)
    distance[ok] = ((mtov[ok] - np.median(mtov[ok])) / np.std(mtov[ok])) ** 2 + (
        (r14[ok] - np.median(r14[ok])) / np.std(r14[ok])
    ) ** 2
    idx = int(np.argmin(distance))
    print(
        f"Fiducial EOS: sample {idx}, M_TOV = {mtov[idx]:.3f} Msun, R_1.4 = {r14[idx]:.2f} km"
    )

    # Fiducial EOS for the postprocessing plots
    injection = {
        "masses_EOS": masses_all[idx],
        "radii_EOS": radii_all[idx],
        "Lambda_EOS": np.asarray(post["Lambdas_EOS"])[idx],
        "n": np.asarray(post["n"])[idx],
        "p": np.asarray(post["p"])[idx],
        "e": np.asarray(post["e"])[idx],
        "cs2": np.asarray(post["cs2"])[idx],
    }
    np.savez(HERE / "injection_eos.npz", **injection)

    n_params = len(masses_all)
    parameters = {
        key: float(np.asarray(value)[idx])
        for key, value in post.items()
        if np.asarray(value).shape == (n_params,)
    }
    parameters.update({"M_TOV": float(mtov[idx]), "R_1.4": float(r14[idx])})
    (HERE / "injection_parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n"
    )

    # Mock observations
    rng = np.random.default_rng(SEED)
    true_masses = rng.uniform(M_MIN, mtov[idx] - 0.1, N_OBSERVATIONS)
    true_radii = np.array(
        [radius_at(masses_all[idx], radii_all[idx], m) for m in true_masses]
    )
    observed_masses = true_masses + STD_MASS * rng.standard_normal(N_OBSERVATIONS)
    observed_radii = true_radii + STD_RADIUS * rng.standard_normal(N_OBSERVATIONS)
    observations = [
        {
            "name": f"MOCK{i:03d}",
            "mean_mass": round(float(m), 4),
            "mean_radius": round(float(r), 4),
            "std_mass": STD_MASS,
            "std_radius": STD_RADIUS,
            "correlation": 0.0,
            "true_mass": round(float(mt), 4),
            "true_radius": round(float(rt), 4),
        }
        for i, (m, r, mt, rt) in enumerate(
            zip(observed_masses, observed_radii, true_masses, true_radii)
        )
    ]
    (HERE / "mock_observations.json").write_text(
        json.dumps(observations, indent=2) + "\n"
    )
    print(f"Wrote {HERE / 'injection_eos.npz'}, {HERE / 'injection_parameters.json'}")
    print(f"Wrote {N_OBSERVATIONS} observations to {HERE / 'mock_observations.json'}")


if __name__ == "__main__":
    main()
