"""Tests for the NICER headline analyses: registry, extracted samples and flows.

The extracted samples and trained flows are part of the repository, so these
tests check them against the headline mass and radius that each paper quotes.
"""

import json

import numpy as np
import pytest

from jesterTOV.inference.data.nicer_analyses import (
    NICER_ANALYSES,
    NICER_FLOWS_DIR,
    REPO_ROOT,
    HeadlineValue,
    get_nicer_analysis,
    latest_nicer_analyses,
)
from jesterTOV.inference.likelihoods.nicer import resolve_nicer_model_dir

EXPECTED_KEYS = {
    "j0030/riley",
    "j0030/miller",
    "j0030/vinciguerra",
    "j0030/kini",
    "j0437/choudhury",
    "j0437/stammler",
    "j0437/miller",
    "j0614/mauviard",
    "j0614/miller",
    "j0740/riley",
    "j0740/miller",
    "j0740/salmi",
    "j0740/dittmann",
    "j1614/mauviard",
}

ANALYSIS_IDS = [a.key for a in NICER_ANALYSES]

# Analyses whose public samples are known not to reproduce the paper's numbers
# (see ``NICERAnalysis.release_note``) are expected to fail the headline check.
HEADLINE_CASES = [
    pytest.param(
        a,
        id=a.key,
        marks=(
            [pytest.mark.xfail(reason=a.release_note, strict=True)]
            if a.release_note
            else []
        ),
    )
    for a in NICER_ANALYSES
]


def _quantiles(x: np.ndarray) -> tuple[float, float, float]:
    lo, med, hi = np.percentile(x, [16.0, 50.0, 84.0])
    return float(lo), float(med), float(hi)


def _assert_matches_headline(samples: np.ndarray, headline, name: str) -> None:
    """Median within 10% of the 1-sigma width, error bars within 15%.

    An extra 0.01 absorbs the rounding of the quoted numbers.
    """
    lo, med, hi = _quantiles(samples)
    sigma = 0.5 * (headline.plus + headline.minus)
    assert (
        abs(med - headline.median) <= 0.1 * sigma + 0.01
    ), f"{name} median {med:.3f} vs quoted {headline.median:.3f}"
    assert (
        abs((hi - med) - headline.plus) <= 0.15 * headline.plus + 0.01
    ), f"{name} upper error {hi - med:.3f} vs quoted {headline.plus:.3f}"
    assert (
        abs((med - lo) - headline.minus) <= 0.15 * headline.minus + 0.01
    ), f"{name} lower error {med - lo:.3f} vs quoted {headline.minus:.3f}"


class TestRegistry:
    def test_all_headline_analyses_present(self):
        assert {a.key for a in NICER_ANALYSES} == EXPECTED_KEYS

    def test_keys_are_unique(self):
        keys = [a.key for a in NICER_ANALYSES]
        assert len(keys) == len(set(keys))

    def test_model_dir_layout(self):
        for analysis in NICER_ANALYSES:
            assert (
                analysis.model_dir
                == NICER_FLOWS_DIR / analysis.pulsar / analysis.author
            )
            assert analysis.relative_model_dir == (
                f"jesterTOV/inference/flows/models/nicer/{analysis.key}"
            )

    def test_get_nicer_analysis(self):
        assert get_nicer_analysis("J0437/Stammler").label == "Stammler et al. 2026"
        with pytest.raises(KeyError, match="Unknown NICER analysis"):
            get_nicer_analysis("j0437/nobody")

    def test_links(self):
        analysis = get_nicer_analysis("j0740/riley")
        assert analysis.inspire_url == "https://inspirehep.net/literature/1863307"
        assert analysis.zenodo_url == "https://zenodo.org/records/7096886"

    def test_latest_analyses(self):
        assert {a.key for a in latest_nicer_analyses()} == {
            "j0030/kini",
            "j0030/miller",
            "j0437/stammler",
            "j0437/miller",
            "j0614/mauviard",
            "j0614/miller",
            "j0740/salmi",
            "j0740/dittmann",
            "j1614/mauviard",
        }

    def test_no_stray_model_dirs(self):
        """Every directory under flows/models/nicer belongs to a registered analysis."""
        found = {
            f"{psr.name}/{author.name}"
            for psr in NICER_FLOWS_DIR.iterdir()
            if psr.is_dir()
            for author in psr.iterdir()
            if author.is_dir()
        }
        assert found == EXPECTED_KEYS


@pytest.mark.parametrize("analysis", NICER_ANALYSES, ids=ANALYSIS_IDS)
class TestExtractedSamples:
    def test_samples_file(self, analysis):
        data = np.load(analysis.samples_file)
        assert set(data.files) >= {"mass", "radius", "metadata"}
        assert data["mass"].shape == data["radius"].shape
        assert len(data["mass"]) >= 10_000
        metadata = json.loads(str(data["metadata"]))
        assert metadata["key"] == analysis.key
        assert metadata["zenodo_record"] == analysis.zenodo_record


@pytest.mark.parametrize("analysis", HEADLINE_CASES)
def test_samples_reproduce_paper_headline(analysis):
    """The extracted samples give the mass and radius quoted in the paper."""
    data = np.load(analysis.samples_file)
    _assert_matches_headline(data["mass"], analysis.mass, f"{analysis.key} mass")
    _assert_matches_headline(data["radius"], analysis.radius, f"{analysis.key} radius")


@pytest.mark.parametrize("analysis", NICER_ANALYSES, ids=ANALYSIS_IDS)
class TestTrainedFlows:
    def test_flow_files(self, analysis):
        for name in (
            "flow_weights.eqx",
            "flow_kwargs.json",
            "metadata.json",
            "config.yaml",
        ):
            assert (analysis.model_dir / name).is_file(), f"{analysis.key}: {name}"

    def test_flow_reproduces_training_samples(self, analysis):
        """Flow samples match the median and 68% interval of the training data."""
        import jax

        from jesterTOV.inference.flows.flow import Flow

        data = np.load(analysis.samples_file)
        flow = Flow.from_directory(str(analysis.model_dir))
        samples = np.asarray(flow.sample(jax.random.key(0), (20_000,)))
        for i, name in enumerate(("mass", "radius")):
            lo, med, hi = _quantiles(data[name])
            target = HeadlineValue(med, hi - med, med - lo)
            _assert_matches_headline(
                samples[:, i], target, f"{analysis.key} flow {name}"
            )


class TestModelDirResolution:
    def test_repo_relative_path_from_other_cwd(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        resolved = resolve_nicer_model_dir(
            "jesterTOV/inference/flows/models/nicer/j0437/stammler"
        )
        assert resolved == str(
            REPO_ROOT / "jesterTOV/inference/flows/models/nicer/j0437/stammler"
        )

    def test_absolute_path_unchanged(self, tmp_path):
        assert resolve_nicer_model_dir(str(tmp_path)) == str(tmp_path.resolve())

    def test_cwd_relative_path_wins(self, tmp_path, monkeypatch):
        (tmp_path / "my_flow").mkdir()
        monkeypatch.chdir(tmp_path)
        assert resolve_nicer_model_dir("my_flow") == str(
            (tmp_path / "my_flow").resolve()
        )

    def test_missing_path_raises(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="NICER flow directory"):
            resolve_nicer_model_dir("does/not/exist")
