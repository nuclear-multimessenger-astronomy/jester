"""Tests for likelihood data passed to compiled functions as arguments (``data_as_arguments``).

With ``data_as_arguments: true``, the mock M-R observations are arguments of the compiled programs instead of
constants built into them. Two catalogues with the same number of observations then lower to the same program,
so a new catalogue reuses the compiled program (from the persistent cache) instead of compiling again. The values
must not change.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jesterTOV.inference.config import schema
from jesterTOV.inference.likelihoods import factory
from jesterTOV.inference.likelihoods.combined import CombinedLikelihood
from jesterTOV.inference.likelihoods.mock_mr import StackedMockMassRadiusLikelihood
from jesterTOV.inference.likelihoods.radio import RadioTimingLikelihood
from jesterTOV.inference.samplers.jester_sampler import jit_with_likelihood_data

DATA_KEYS = {
    "mean_mass",
    "mean_radius",
    "std_mass",
    "std_radius",
    "rho",
    "mass_samples",
}

MASSES = jnp.linspace(0.5, 2.1, 100)
RADII = 13.0 - 1.0 * (MASSES - 0.5) ** 2
PARAMS = {"masses_EOS": MASSES, "radii_EOS": RADII}


def _catalogue(seed: int, n: int = 5) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        {
            "name": f"MOCK{i}",
            "mean_mass": float(rng.uniform(1.0, 2.0)),
            "mean_radius": float(rng.uniform(11.0, 13.0)),
            "std_mass": 0.1,
            "std_radius": 0.5,
            "correlation": float(rng.uniform(-0.3, 0.3)),
        }
        for i in range(n)
    ]


def _combined(seed: int, data_as_arguments: bool) -> CombinedLikelihood:
    """Radio (no data arrays) plus a stacked mock M-R likelihood, as in the jester configs."""
    return CombinedLikelihood(
        [
            RadioTimingLikelihood(psr_name="J0740+6620", mean=2.08, std=0.07),
            StackedMockMassRadiusLikelihood(
                _catalogue(seed),
                N_masses_evaluation=50,
                data_as_arguments=data_as_arguments,
            ),
        ]
    )


def test_data_arrays_only_with_option():
    off = StackedMockMassRadiusLikelihood(_catalogue(0))
    on = StackedMockMassRadiusLikelihood(_catalogue(0), data_as_arguments=True)
    assert off.data_arrays() == {}
    assert set(on.data_arrays()) == DATA_KEYS
    np.testing.assert_array_equal(on.data_arrays()["mean_mass"], on._mean_mass)
    # The combined likelihood prefixes the keys of each member with its index
    assert set(_combined(0, True).data_arrays()) == {f"1/{k}" for k in DATA_KEYS}
    assert _combined(0, False).data_arrays() == {}


def test_bind_data_swaps_and_restores():
    a = StackedMockMassRadiusLikelihood(_catalogue(0), data_as_arguments=True)
    b = StackedMockMassRadiusLikelihood(_catalogue(1), data_as_arguments=True)
    original = a.data_arrays()
    with a.bind_data(b.data_arrays()):
        # Inside, a evaluates with b's data
        assert float(a.evaluate(PARAMS)) == pytest.approx(
            float(b.evaluate(PARAMS)), rel=1e-12
        )
    for key, value in a.data_arrays().items():
        assert value is original[key]


@pytest.mark.parametrize("seed", [0, 1])
def test_jitted_values_unchanged(seed):
    plain = _combined(seed, data_as_arguments=False)
    with_args = _combined(seed, data_as_arguments=True)
    expected = float(plain.evaluate(PARAMS))
    f = jit_with_likelihood_data(lambda p: with_args.evaluate(p), with_args)
    assert float(f(PARAMS)) == pytest.approx(expected, rel=1e-12)


def _hlo(likelihood, fn_factory):
    return (
        jit_with_likelihood_data(fn_factory(likelihood), likelihood)
        .lower(PARAMS)
        .as_text()
    )


def test_program_does_not_depend_on_data():
    def direct(lik):
        return lambda p: lik.evaluate(p)

    on = [_hlo(_combined(seed, True), direct) for seed in (0, 1)]
    off = [_hlo(_combined(seed, False), direct) for seed in (0, 1)]
    assert on[0] == on[1]
    # Without the option the data are constants, so the programs differ (the test can fail)
    assert off[0] != off[1]


def test_nested_jit_inside_boundary():
    """The samplers wrap the likelihood in a jax.jit of its own, traced inside the boundary."""

    def nested(lik):
        inner = jax.jit(lambda p: lik.evaluate(p))
        return lambda p: inner(p) + 1.0

    likelihoods = [_combined(seed, True) for seed in (0, 1)]
    hlos = [_hlo(lik, nested) for lik in likelihoods]
    assert hlos[0] == hlos[1]
    for seed, lik in zip((0, 1), likelihoods):
        expected = float(_combined(seed, False).evaluate(PARAMS)) + 1.0
        f = jit_with_likelihood_data(nested(lik), lik)
        assert float(f(PARAMS)) == pytest.approx(expected, rel=1e-12)


def test_nested_jit_called_eagerly_first_keeps_values():
    """If the inner jax.jit already ran outside the boundary, JAX reuses that trace (with the data as
    constants), so the program is no longer shared between catalogues. The values must still be right.
    """

    def nested(lik):
        inner = jax.jit(lambda p: lik.evaluate(p))
        inner(PARAMS)  # eager call with the concrete data first
        return lambda p: inner(p) + 1.0

    for seed in (0, 1):
        lik = _combined(seed, True)
        expected = float(_combined(seed, False).evaluate(PARAMS)) + 1.0
        f = jit_with_likelihood_data(nested(lik), lik)
        assert float(f(PARAMS)) == pytest.approx(expected, rel=1e-12)


def test_without_data_arrays_is_plain_jit():
    lik = _combined(0, False)
    f = jit_with_likelihood_data(lambda p: lik.evaluate(p), lik)
    assert float(f(PARAMS)) == pytest.approx(float(lik.evaluate(PARAMS)), rel=1e-12)


def test_subset_keeps_option():
    lik = StackedMockMassRadiusLikelihood(_catalogue(0), data_as_arguments=True)
    sub = lik.subset(["MOCK1", "MOCK3"])
    assert set(sub.data_arrays()) == DATA_KEYS
    assert sub.data_arrays()["mean_mass"].shape == (2,)


@pytest.mark.parametrize("flag", [False, True])
def test_config_option_reaches_likelihood(tmp_path, flag):
    path = tmp_path / "mock.json"
    path.write_text(json.dumps(_catalogue(0)))
    config = schema.MockMassRadiusLikelihoodConfig(
        json_file=str(path), N_masses_evaluation=20, data_as_arguments=flag
    )
    lik = factory.create_combined_likelihood(
        [config]
    )  # a single likelihood is returned as it is
    assert isinstance(lik, StackedMockMassRadiusLikelihood)
    assert lik.data_as_arguments is flag
