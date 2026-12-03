"""Download NICER headline posteriors from Zenodo and train their flows.

For every analysis in :data:`jesterTOV.inference.data.nicer_analyses.NICER_ANALYSES`
this script

1. downloads the one Zenodo file that holds the headline M-R samples into
   ``zenodo_data/<record>/`` (cached, gitignored),
2. extracts the headline samples into
   ``jesterTOV/inference/flows/models/nicer/<pulsar>/<author>/samples.npz``,
   turning weighted samples into equal-weight samples,
3. writes the flow training configuration ``config.yaml`` next to it, and
4. optionally trains the flow (``TRAIN_FLOWS = True``).

Run it with

.. code-block:: bash

    uv run python jesterTOV/inference/data/NICER/download_nicer.py

Most files are a few MB, but some Zenodo records ship the headline samples only
inside a large archive (Vinciguerra et al.: 6.9 GB, Riley et al. 2019: 390 MB).
"""

from __future__ import annotations

import io
import json
import shutil
import tarfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import yaml

from jesterTOV.inference.data.nicer_analyses import NICER_ANALYSES, NICERAnalysis

# ============================================================
# Settings
# ============================================================

# Analyses to process, e.g. ["j0437/stammler"]. None processes all of them.
ANALYSES: list[str] | None = None

# Re-download and re-extract even if the files already exist.
IGNORE_CACHE: bool = False

# Store at most this many samples per analysis.
MAX_SAMPLES: int = 100_000

# Seed for subsampling and for resampling weighted posteriors.
SEED: int = 42

# Train the flows after extracting the samples (a few minutes each on a CPU).
TRAIN_FLOWS: bool = False

# Flow training settings written to every config.yaml.
FLOW_TRAINING_CONFIG: dict = {
    "posterior_file": "samples.npz",
    "output_dir": ".",
    "parameter_names": ["mass", "radius"],
    "num_epochs": 3000,
    "learning_rate": 1.0e-3,
    "max_patience": 100,
    "batch_size": 512,
    "val_prop": 0.2,
    "seed": 0,
    "flow_type": "masked_autoregressive_flow",
    "flow_layers": 1,
    "nn_depth": 4,
    "nn_width": 50,
    "nn_block_dim": 8,
    "invert": True,
    "transformer": "rational_quadratic_spline",
    "transformer_knots": 10,
    "transformer_interval": 5.0,
    "max_samples": 50_000,
    "standardize": True,
    "standardization_method": "zscore",
    "plot_corner": True,
    "plot_losses": True,
    "cond_dim": None,
}


# ============================================================
# Download
# ============================================================


def download(analysis: NICERAnalysis) -> Path:
    """Download the Zenodo file of an analysis unless it is cached."""
    path = analysis.cache_path
    if path.exists() and not IGNORE_CACHE:
        print(f"  cached: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    print(f"  downloading {analysis.zenodo_file_url}")
    urlretrieve(analysis.zenodo_file_url, partial)
    partial.rename(path)
    print(f"  saved {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


# ============================================================
# Extraction
# ============================================================


def read_table(analysis: NICERAnalysis, path: Path) -> np.ndarray:
    """Read the samples table, from inside the archive if needed."""
    if analysis.archive_member is None:
        return np.loadtxt(path, comments="#")

    # Stream through the archive: the member is found without reading the
    # whole (possibly multi-GB) tarball into memory.
    with tarfile.open(path, "r|*") as tar:
        for member in tar:
            if member.name.endswith(analysis.archive_member):
                handle = tar.extractfile(member)
                if handle is None:
                    break
                return np.loadtxt(io.BytesIO(handle.read()), comments="#")
    raise FileNotFoundError(f"'{analysis.archive_member}' not found in {path}")


def to_equal_weight_samples(
    analysis: NICERAnalysis, table: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return equal-weight (mass, radius) samples and whether they were resampled."""
    fmt = analysis.sample_format
    if fmt == "mass_radius":
        mass, radius, weights = table[:, 0], table[:, 1], None
    elif fmt == "radius_mass":
        mass, radius, weights = table[:, 1], table[:, 0], None
    elif fmt == "radius_mass_weight":
        mass, radius, weights = table[:, 1], table[:, 0], table[:, 2]
    elif fmt == "weight_loglike_mass_radius":
        mass, radius, weights = table[:, 2], table[:, 3], table[:, 0]
    else:
        raise ValueError(f"Unknown sample format '{fmt}'")

    if weights is None:
        n_keep = min(MAX_SAMPLES, len(mass))
        idx = rng.permutation(len(mass))[:n_keep]
        return mass[idx], radius[idx], False

    # Importance-resample the weighted samples into an equal-weight posterior.
    n_draw = min(MAX_SAMPLES, len(mass))
    idx = rng.choice(len(mass), size=n_draw, replace=True, p=weights / weights.sum())
    return mass[idx], radius[idx], True


def extract(analysis: NICERAnalysis, path: Path) -> None:
    """Extract the headline samples of an analysis into samples.npz."""
    out = analysis.samples_file
    if out.exists() and not IGNORE_CACHE:
        print(f"  samples exist: {out}")
        return

    table = read_table(analysis, path)
    rng = np.random.default_rng(SEED)
    mass, radius, resampled = to_equal_weight_samples(analysis, table, rng)

    metadata = {
        "key": analysis.key,
        "label": analysis.label,
        "psr_name": analysis.psr_name,
        "group": analysis.group,
        "model": analysis.model,
        "data": analysis.data,
        "notes": analysis.notes,
        "reference": analysis.reference,
        "arxiv_id": analysis.arxiv_id,
        "inspire_url": analysis.inspire_url,
        "inspire_texkey": analysis.inspire_texkey,
        "zenodo_record": analysis.zenodo_record,
        "zenodo_file": analysis.zenodo_file,
        "archive_member": analysis.archive_member,
        "sample_format": analysis.sample_format,
        "n_source_rows": int(table.shape[0]),
        "n_samples": int(len(mass)),
        "resampled_from_weights": resampled,
        "seed": SEED,
        "headline_mass": [
            analysis.mass.median,
            analysis.mass.plus,
            analysis.mass.minus,
        ],
        "headline_radius": [
            analysis.radius.median,
            analysis.radius.plus,
            analysis.radius.minus,
        ],
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        mass=mass.astype(np.float32),
        radius=radius.astype(np.float32),
        metadata=np.array(json.dumps(metadata)),
    )

    q_m = np.percentile(mass, [16, 50, 84])
    q_r = np.percentile(radius, [16, 50, 84])
    print(
        f"  wrote {out.name}: n={len(mass):,} | "
        f"M = {q_m[1]:.3f} +{q_m[2] - q_m[1]:.3f} -{q_m[1] - q_m[0]:.3f} "
        f"(paper {analysis.mass.median}) | "
        f"R = {q_r[1]:.2f} +{q_r[2] - q_r[1]:.2f} -{q_r[1] - q_r[0]:.2f} "
        f"(paper {analysis.radius.median})"
    )


def write_training_config(analysis: NICERAnalysis) -> Path:
    """Write the flow training configuration next to the samples."""
    config_path = analysis.model_dir / "config.yaml"
    header = (
        f"# Flow for {analysis.label}, PSR {analysis.psr_name}: "
        f"{analysis.model} ({analysis.data})\n"
        f"# Train with: uv run train_jester_flow {analysis.relative_model_dir}/config.yaml\n"
    )
    with open(config_path, "w") as f:
        f.write(header)
        yaml.safe_dump(FLOW_TRAINING_CONFIG, f, sort_keys=False)
    return config_path


def train(config_path: Path) -> None:
    from jesterTOV.inference.flows.config import FlowTrainingConfig
    from jesterTOV.inference.flows.train_flow import train_flow_from_config

    train_flow_from_config(FlowTrainingConfig.from_yaml(config_path))


# ============================================================
# Main
# ============================================================


def main() -> None:
    selected = [
        a
        for a in NICER_ANALYSES
        if ANALYSES is None or a.key in {k.lower() for k in ANALYSES}
    ]
    for analysis in selected:
        print(
            f"\n[{analysis.key}] {analysis.label} -- {analysis.model} ({analysis.data})"
        )
        path = download(analysis)
        extract(analysis, path)
        config_path = write_training_config(analysis)
        if TRAIN_FLOWS:
            figures = analysis.model_dir / "figures"
            if figures.exists():
                shutil.rmtree(figures)
            train(config_path)


if __name__ == "__main__":
    main()
