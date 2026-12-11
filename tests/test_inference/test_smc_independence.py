"""Tests of the independence moves of SMC-RW (independence_probability > 0).

The moves draw from a multivariate Student-t fitted to the particles in logit coordinates of the prior box
and are accepted by Metropolis-Hastings, mixed with the random-walk moves at random. Since the mixture is a
valid MH kernel for the tempered target, the posterior and evidence must be those of the plain random walk.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import stats

from jesterTOV.inference.base import CombinePrior, LikelihoodBase, UniformPrior


class _CorrelatedGaussianLikelihood(LikelihoodBase):
    """log L = -0.5 (x - mu)^T P (x - mu) over the first three of ten coordinates in the unit box."""

    def __init__(self, mu, cov):
        super().__init__()
        self.mu = jnp.asarray(mu)
        self.precision = jnp.linalg.inv(jnp.asarray(cov))

    def evaluate(self, params):
        x = jnp.stack([params[f"x{i}"] for i in range(3)]) - self.mu
        return -0.5 * x @ self.precision @ x


MU = np.array([0.4, 0.55, 0.5])
COV = np.array([[0.04, 0.03, 0.0], [0.03, 0.04, 0.0], [0.0, 0.0, 0.01]]) * 0.25


def _run(independence_probability, n_mcmc_steps, random_walk_sigma=0.5, seed=0):
    from jesterTOV.inference.config.schema import SMCRandomWalkSamplerConfig
    from jesterTOV.inference.samplers.blackjax.smc.random_walk import (
        BlackJAXSMCRandomWalkSampler,
    )

    config = SMCRandomWalkSamplerConfig(
        n_particles=2000,
        n_mcmc_steps=n_mcmc_steps,
        target_ess=0.9,
        random_walk_sigma=random_walk_sigma,
        independence_probability=independence_probability,
        log_prob_batch_size=500,
        n_eos_samples=2000,
        output_dir="./test_output/",
    )
    prior = CombinePrior(
        [UniformPrior(0.0, 1.0, parameter_names=[f"x{i}"]) for i in range(10)]
    )
    sampler = BlackJAXSMCRandomWalkSampler(
        likelihood=_CorrelatedGaussianLikelihood(MU, COV),
        prior=prior,
        sample_transforms=[],
        likelihood_transforms=[],
        config=config,
    )
    sampler.sample(jax.random.PRNGKey(seed))
    return sampler


def test_proposal_log_density_matches_scipy():
    """The independence proposal: a multivariate t in z = logit((x - lo) / (hi - lo)), as a density in x."""
    from jesterTOV.inference.samplers.blackjax.smc.independence import (
        BoxLogit,
        student_t_log_density,
    )

    box = BoxLogit(jnp.array([0.0, -2.0, 10.0]), jnp.array([1.0, 3.0, 20.0]))
    mean, cov = jnp.array([0.1, -0.3, 0.5]), jnp.array(
        [[1.0, 0.2, 0.0], [0.2, 0.5, 0.1], [0.0, 0.1, 2.0]]
    )
    chol = jnp.linalg.cholesky(cov)
    x = jnp.array([0.3, 1.2, 14.0])
    z = box.to_z(x)
    expected = stats.multivariate_t(np.asarray(mean), np.asarray(cov), df=5.0).logpdf(
        np.asarray(z)
    ) + float(box.log_abs_dz_dx(x))
    got = student_t_log_density(z, mean, chol, 5.0) + box.log_abs_dz_dx(x)
    assert float(got) == pytest.approx(expected, rel=1e-10)
    np.testing.assert_allclose(box.to_x(z), x, rtol=1e-12)


def test_posterior_and_evidence_with_independence_moves():
    """Correlated Gaussian well inside the box: logZ = log((2 pi)^{3/2} |C|^{1/2}) (unit box volume)."""
    sampler = _run(independence_probability=0.7, n_mcmc_steps=2)
    samples = sampler.get_samples()
    x = np.stack([np.asarray(samples[f"x{i}"]) for i in range(3)], axis=1)
    np.testing.assert_allclose(x.mean(0), MU, atol=0.01)
    np.testing.assert_allclose(np.cov(x.T), COV, atol=0.0015)
    expected = 0.5 * np.log(np.linalg.det(2 * np.pi * COV))
    assert sampler.metadata["logZ"] == pytest.approx(expected, abs=0.15)
    # the unconstrained coordinates stay uniform
    assert float(jnp.mean(samples["x7"])) == pytest.approx(0.5, abs=0.02)
    assert float(jnp.std(samples["x7"])) == pytest.approx(np.sqrt(1 / 12), rel=0.05)


def test_pure_independence_moves():
    sampler = _run(independence_probability=1.0, n_mcmc_steps=2)
    samples = sampler.get_samples()
    x = np.stack([np.asarray(samples[f"x{i}"]) for i in range(3)], axis=1)
    np.testing.assert_allclose(x.mean(0), MU, atol=0.01)
    assert sampler.metadata["mean_acceptance"] > 0.3


def test_refreshed_fraction():
    """A particle that accepts an independence move in a tempering step is a fresh draw from the proposal;
    the fraction of such particles is recorded per step (zero for the plain random walk).
    """
    rw = _run(independence_probability=0.0, n_mcmc_steps=2)
    ind = _run(independence_probability=0.7, n_mcmc_steps=2)
    assert rw.metadata["mean_refreshed"] == 0.0
    assert ind.metadata["mean_refreshed"] > 0.4
    assert len(ind.metadata["refreshed_history"]) == ind.metadata["annealing_steps"]
