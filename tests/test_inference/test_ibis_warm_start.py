"""Tests for smc-pp's ``warm_start_from``: start from a previous run's posterior instead of
running SMC on the background likelihoods first."""

import jax
import numpy as np
import pytest

from jesterTOV.inference.samplers.blackjax.smc.ibis import (
    check_warm_start_config,
    warm_start_particles,
)


def _config(likelihoods, eos=None, tov=None, sampler_type="smc-rw"):
    return {
        "eos": eos or {"type": "metamodel_cse", "nb_CSE": 8},
        "tov": tov or {"type": "gr", "backend": "diffrax"},
        "likelihoods": likelihoods,
        "sampler": {"type": sampler_type},
    }


RADIO = {
    "type": "radio",
    "enabled": True,
    "pulsars": [{"name": "J0740", "mass_mean": 2.08}],
}
CONSTRAINTS = {"type": "constraints_eos", "enabled": True}
MOCK = {"type": "mock_mr", "enabled": True, "json_file": "mock.json"}


def test_warm_start_particles_resamples_the_posterior():
    posterior = {
        "a": np.arange(10.0),
        "b": np.arange(10.0) * 2,
        "log_prob": np.zeros(10),
    }
    out = warm_start_particles(posterior, ["a", "b"], 25, jax.random.key(0))
    assert set(out) == {"a", "b"}
    assert out["a"].shape == (25,)
    # rows stay together: b = 2a for every resampled particle
    np.testing.assert_allclose(np.asarray(out["b"]), 2 * np.asarray(out["a"]))
    assert set(np.asarray(out["a"]).tolist()) <= set(range(10))


def test_warm_start_particles_uses_weights_and_full_arrays():
    """The full arrays (*_full) hold all samples when the stored posterior was thinned to
    n_eos_samples; weights (nested sampling) decide which samples are drawn."""
    weights = np.zeros(6)
    weights[[1, 4]] = 0.5
    posterior = {
        "a": np.array([100.0, 101.0]),  # thinned copy, must not be used
        "a_full": np.arange(6.0),
        "weights_full": weights,
    }
    out = warm_start_particles(posterior, ["a"], 200, jax.random.key(1))
    assert set(np.asarray(out["a"]).tolist()) == {1.0, 4.0}


def test_warm_start_particles_missing_parameter_raises():
    with pytest.raises(ValueError, match="missing"):
        warm_start_particles({"a": np.zeros(3)}, ["a", "b"], 5, jax.random.key(0))


def test_check_warm_start_config_accepts_background_only_source():
    prev = _config([CONSTRAINTS, RADIO])
    current = _config([CONSTRAINTS, RADIO, MOCK], sampler_type="smc-pp")
    check_warm_start_config(prev, current, event_type="mock_mr")


def test_check_warm_start_config_rejects_other_background():
    prev = _config([CONSTRAINTS])
    current = _config([CONSTRAINTS, RADIO, MOCK], sampler_type="smc-pp")
    with pytest.raises(ValueError, match="likelihoods"):
        check_warm_start_config(prev, current, event_type="mock_mr")


def test_check_warm_start_config_rejects_source_with_events():
    prev = _config([CONSTRAINTS, RADIO, MOCK])
    current = _config([CONSTRAINTS, RADIO, MOCK], sampler_type="smc-pp")
    with pytest.raises(ValueError, match="mock_mr"):
        check_warm_start_config(prev, current, event_type="mock_mr")


def test_check_warm_start_config_rejects_other_eos_but_not_other_tov_backend():
    prev = _config([CONSTRAINTS, RADIO], eos={"type": "metamodel_cse", "nb_CSE": 4})
    current = _config([CONSTRAINTS, RADIO, MOCK], sampler_type="smc-pp")
    with pytest.raises(ValueError, match="eos"):
        check_warm_start_config(prev, current, event_type="mock_mr")
    prev = _config([CONSTRAINTS, RADIO], tov={"type": "gr", "backend": "kernel"})
    check_warm_start_config(prev, current, event_type="mock_mr")  # warns only


def test_config_warm_start_from():
    from jesterTOV.inference.config.schema import SMCPartialPosteriorsSamplerConfig

    assert SMCPartialPosteriorsSamplerConfig().warm_start_from is None
    cfg = SMCPartialPosteriorsSamplerConfig(
        warm_start_from="../radio/outdir/results.h5"
    )
    assert cfg.warm_start_from == "../radio/outdir/results.h5"


def test_parser_resolves_warm_start_from_relative_to_config(tmp_path):
    import shutil
    from pathlib import Path

    from jesterTOV.inference.config.parser import load_config

    example = (
        Path(__file__).parents[2]
        / "examples/inference/smc_data_tempering/radio_mock_mr_pp"
    )
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    shutil.copy(example / "prior.prior", run_dir / "prior.prior")
    text = (example / "config.yaml").read_text()
    text = text.replace(
        "../mock_observations.json", str(example.parent / "mock_observations.json")
    )
    text = text.replace(
        "../injection_eos.npz", str(example.parent / "injection_eos.npz")
    )
    (run_dir / "config.yaml").write_text(text)
    config = load_config(run_dir / "config.yaml")
    assert config.sampler.warm_start_from == str(
        (tmp_path / "radio/outdir/results.h5").resolve()
    )
