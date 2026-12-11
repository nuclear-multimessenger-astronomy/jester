"""Tests for StackedMockMassRadiusLikelihood.

The stacked likelihood must reproduce the sum of the per-observation
MockMassRadiusLikelihood values, and its per-event interface (used by the
smc-pp / IBIS sampler) must agree with evaluating each observation alone.
"""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from jesterTOV.inference.config import schema
from jesterTOV.inference.likelihoods import factory
from jesterTOV.inference.likelihoods.mock_mr import (
    MockMassRadiusLikelihood,
    StackedMockMassRadiusLikelihood,
)

OBSERVATIONS = [
    {
        "name": "PSR0",
        "mean_mass": 1.2,
        "mean_radius": 12.3,
        "std_mass": 0.1,
        "std_radius": 0.4,
        "correlation": 0.1,
    },
    {
        "name": "PSR1",
        "mean_mass": 1.6,
        "mean_radius": 12.0,
        "std_mass": 0.05,
        "std_radius": 0.6,
        "correlation": -0.3,
    },
    {
        "name": "PSR2",
        "mean_mass": 2.0,
        "mean_radius": 11.2,
        "std_mass": 0.15,
        "std_radius": 0.8,
        "correlation": 0.0,
    },
]

# A toy M-R curve with M_TOV = 2.1, so the penalty is active for PSR2
MASSES = jnp.linspace(0.5, 2.1, 100)
RADII = 13.0 - 1.0 * (MASSES - 0.5) ** 2
PARAMS = {"masses_EOS": MASSES, "radii_EOS": RADII}


def _per_observation(**kwargs):
    return [
        MockMassRadiusLikelihood(
            psr_name=o["name"],
            mean_mass=o["mean_mass"],
            mean_radius=o["mean_radius"],
            std_mass=o["std_mass"],
            std_radius=o["std_radius"],
            correlation=o["correlation"],
            **kwargs,
        )
        for o in OBSERVATIONS
    ]


@pytest.fixture
def stacked():
    return StackedMockMassRadiusLikelihood(
        OBSERVATIONS, penalty_value=-20.0, N_masses_evaluation=200, seed=7
    )


def test_per_event_matches_individual_likelihoods(stacked):
    singles = _per_observation(penalty_value=-20.0, N_masses_evaluation=200, seed=7)
    expected = np.array([float(lik.evaluate(PARAMS)) for lik in singles])
    per_event = np.asarray(stacked.evaluate_per_event(PARAMS))
    np.testing.assert_allclose(per_event, expected, rtol=1e-10)
    np.testing.assert_allclose(
        float(stacked.evaluate(PARAMS)), expected.sum(), rtol=1e-10
    )


def test_single_event_and_subset(stacked):
    per_event = np.asarray(stacked.evaluate_per_event(PARAMS))
    for i in range(len(OBSERVATIONS)):
        np.testing.assert_allclose(
            float(stacked.evaluate_single_event(PARAMS, i)), per_event[i], rtol=1e-12
        )
    sub = stacked.subset(["PSR2", "PSR0"])
    assert sub.event_names == ["PSR2", "PSR0"]
    np.testing.assert_allclose(
        np.asarray(sub.evaluate_per_event(PARAMS)), per_event[[2, 0]], rtol=1e-12
    )
    with pytest.raises(ValueError, match="unknown"):
        stacked.subset(["nope"])
    with pytest.raises(ValueError):
        stacked.subset([])


def test_invalid_correlation_raises():
    bad = [dict(OBSERVATIONS[0], correlation=1.0)]
    with pytest.raises(ValueError, match="Correlation"):
        StackedMockMassRadiusLikelihood(bad)


def test_factory_builds_one_stacked_likelihood(tmp_path):
    path = tmp_path / "mock.json"
    path.write_text(json.dumps(OBSERVATIONS))
    config = schema.MockMassRadiusLikelihoodConfig(
        json_file=str(path), N_masses_evaluation=50, seed=3
    )
    likelihood = factory.create_combined_likelihood([config])
    assert isinstance(likelihood, StackedMockMassRadiusLikelihood)
    assert likelihood.event_names == [o["name"] for o in OBSERVATIONS]
    singles = _per_observation(N_masses_evaluation=50, seed=3)
    np.testing.assert_allclose(
        float(likelihood.evaluate(PARAMS)),
        sum(float(lik.evaluate(PARAMS)) for lik in singles),
        rtol=1e-10,
    )


def test_smc_pp_split_uses_mock_mr_as_event_source(stacked):
    """With radio timing as background, smc-pp assimilates the mock M-R observations."""
    from jesterTOV.inference.likelihoods.combined import CombinedLikelihood
    from jesterTOV.inference.likelihoods.radio import RadioTimingLikelihood
    from jesterTOV.inference.samplers.blackjax.smc.ibis import (
        split_event_and_background_likelihoods,
    )

    radio = RadioTimingLikelihood(psr_name="J0740+6620", mean=2.08, std=0.07)
    background, events = split_event_and_background_likelihoods(
        CombinedLikelihood([radio, stacked])
    )
    assert events is stacked
    assert background is radio

    with pytest.raises(ValueError, match="exactly one"):
        split_event_and_background_likelihoods(radio)
    with pytest.raises(ValueError, match="exactly one"):
        split_event_and_background_likelihoods(CombinedLikelihood([stacked, stacked]))
