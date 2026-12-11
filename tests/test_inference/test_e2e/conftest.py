"""End-to-end test fixtures for inference pipeline.

These fixtures provide lightweight configurations for testing the complete
sampling pipeline. Target runtime is less than 2 minutes per test.
"""

import json
import pytest
import tempfile
from pathlib import Path
from typing import Any, Iterator

import jax
import jax.numpy as jnp

from jesterTOV.inference.samplers import SamplerOutput
from ..test_likelihoods import _save_toy_flow

# Enable 64-bit precision for all E2E tests
jax.config.update("jax_enable_x64", True)


# ============================================================================
# LIGHTWEIGHT HYPERPARAMETER CONSTANTS
# Target: <2 min per test
# ============================================================================

# Transform parameters (reduced for speed)
LIGHTWEIGHT_EOS = {
    "ndat_metamodel": 30,  # 100 -> 30
    "nmax_nsat": 2.0,
    "crust_name": "DH",
}

LIGHTWEIGHT_TOV = {
    "min_nsat_TOV": 0.75,
    "ndat_TOV": 30,  # 100 -> 30
    "nb_masses": 20,  # 100 -> 20
}

# SMC-RW lightweight params
SMC_RW_LIGHTWEIGHT = {
    "n_particles": 100,  # 2000 -> 100
    "n_mcmc_steps": 3,  # 10 -> 3
    "target_ess": 0.9,
    "random_walk_sigma": 0.1,
}

# SMC-RW lightweight params, tuned for the mock/untrained GW-event flows
# (see mock_gw_events_model_dirs): an untrained, randomly-initialized flow
# evaluated at physically-realistic mass/Lambda values produces a very
# peaked/badly-scaled log-likelihood surface as a function of theta. Two
# adjustments compared to the plain chiEFT-only SMC_RW_LIGHTWEIGHT:
# - adaptive_step_size=True, since a single fixed random_walk_sigma tuned
#   for chiEFT alone collapses the acceptance rate to ~0 partway through
#   annealing (see CLAUDE.md's "Adaptive step size (SMC-RW)" section).
# - target_ess lowered to 0.5 (from 0.9): a strict 0.9 target forces the
#   adaptive-lambda root solver into vanishingly small steps against such a
#   peaked likelihood (lambda barely advances after 50+ steps at 0.9); 0.5
#   allows the same larger, noisier per-step jumps IBIS's own outer
#   ess_threshold=0.5 decision already uses, so annealing actually completes.
# Used for both the smc-rw GW baseline and smc-pp's inner config below, so
# the comparison is against a stable, comparably-configured baseline.
SMC_RW_GW_LIGHTWEIGHT = {
    "n_particles": 100,
    "n_mcmc_steps": 8,
    "target_ess": 0.5,
    "random_walk_sigma": 0.1,
    "adaptive_step_size": True,
    "target_acceptance_rate": 0.234,
    "n_pretune_steps": 10,
}

# smc-pp (IBIS) lightweight params -- inner is a plain SMC-RW config
SMC_PP_LIGHTWEIGHT = {
    "ess_threshold": 0.5,
    "n_final_rejuvenation_steps": 3,
    "inner": {"type": "smc-rw", **SMC_RW_GW_LIGHTWEIGHT},
}

# GW likelihood lightweight params, for use with mock_gw_events_model_dirs
GW_LIGHTWEIGHT = {
    "N_masses_evaluation": 20,
    "N_masses_batch_size": 5,
    "event_batch_size": 2,
}

# BlackJAX NS-AW lightweight params
BLACKJAX_NS_AW_LIGHTWEIGHT = {
    "n_live": 100,  # 1400 -> 100
    "n_delete_frac": 0.5,
    "n_target": 20,  # 60 -> 20
    "max_mcmc": 500,  # 5000 -> 500
    "max_proposals": 100,  # 1000 -> 100
    "termination_dlogz": 0.5,  # 0.1 -> 0.5 (less strict for speed)
}

# NEP parameter names (without CSE)
NEP_PARAMS = [
    "E_sat",
    "K_sat",
    "Q_sat",
    "Z_sat",
    "E_sym",
    "L_sym",
    "K_sym",
    "Q_sym",
    "Z_sym",
]


# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def e2e_temp_dir() -> Iterator[Path]:
    """Create a temporary directory for E2E test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def minimal_prior_file(e2e_temp_dir: Path) -> Path:
    """Create a minimal prior file for testing (NEP params only, no CSE)."""
    prior_content = """E_sat = UniformPrior(-16.1, -15.9, parameter_names=["E_sat"])
K_sat = UniformPrior(150.0, 300.0, parameter_names=["K_sat"])
Q_sat = UniformPrior(-500.0, 1100.0, parameter_names=["Q_sat"])
Z_sat = UniformPrior(-2500.0, 1500.0, parameter_names=["Z_sat"])
E_sym = UniformPrior(28.0, 45.0, parameter_names=["E_sym"])
L_sym = UniformPrior(10.0, 200.0, parameter_names=["L_sym"])
K_sym = UniformPrior(-400.0, 200.0, parameter_names=["K_sym"])
Q_sym = UniformPrior(-1000.0, 1500.0, parameter_names=["Q_sym"])
Z_sym = UniformPrior(-2000.0, 1500.0, parameter_names=["Z_sym"])
"""
    prior_file = e2e_temp_dir / "minimal.prior"
    prior_file.write_text(prior_content)
    return prior_file


@pytest.fixture
def spectral_prior_file(e2e_temp_dir: Path) -> Path:
    """Create a prior file for spectral decomposition tests."""
    prior_content = """gamma_0 = UniformPrior(0.2, 2.0, parameter_names=["gamma_0"])
gamma_1 = UniformPrior(-1.6, 1.7, parameter_names=["gamma_1"])
gamma_2 = UniformPrior(-0.6, 0.6, parameter_names=["gamma_2"])
gamma_3 = UniformPrior(-0.02, 0.02, parameter_names=["gamma_3"])
"""
    prior_file = e2e_temp_dir / "spectral.prior"
    prior_file.write_text(prior_content)
    return prior_file


@pytest.fixture
def chieft_prior_file(e2e_temp_dir: Path) -> Path:
    """Create a prior file with nbreak for chiEFT tests (requires CSE)."""
    prior_content = """E_sat = UniformPrior(-16.1, -15.9, parameter_names=["E_sat"])
K_sat = UniformPrior(150.0, 300.0, parameter_names=["K_sat"])
Q_sat = UniformPrior(-500.0, 1100.0, parameter_names=["Q_sat"])
Z_sat = UniformPrior(-2500.0, 1500.0, parameter_names=["Z_sat"])
E_sym = UniformPrior(28.0, 45.0, parameter_names=["E_sym"])
L_sym = UniformPrior(10.0, 200.0, parameter_names=["L_sym"])
K_sym = UniformPrior(-400.0, 200.0, parameter_names=["K_sym"])
Q_sym = UniformPrior(-1000.0, 1500.0, parameter_names=["Q_sym"])
Z_sym = UniformPrior(-2000.0, 1500.0, parameter_names=["Z_sym"])
nbreak = UniformPrior(0.16, 0.32, parameter_names=["nbreak"])
"""
    prior_file = e2e_temp_dir / "chieft.prior"
    prior_file.write_text(prior_content)
    return prior_file


@pytest.fixture
def mock_gw_events_model_dirs(e2e_temp_dir: Path) -> list[Path]:
    """Two cheap, untrained toy normalizing-flow directories standing in for
    trained GW-event flows (same mechanism used by
    TestStackedGWLikelihood -- see test_likelihoods.py::_save_toy_flow).
    Physically nonsensical (random init, no training), but sufficient for
    exercising the smc-pp/IBIS event-assimilation pipeline numerically.

    standardize=True is important here (unlike test_likelihoods.py's own
    numerical-consistency tests, which don't care): without it, the flow's
    native ~N(0,1) density is queried directly at physically-realistic
    mass/Lambda values (e.g. m~1.4, Lambda~300), a huge scale mismatch that
    makes the untrained flow's log-density pathologically spiky as a
    function of theta (annealing lambda jumping straight from ~0 to 1 in a
    single step) -- standardize=True aligns the flow's (fixed, per-event)
    mean/std metadata with realistic physical scales, giving a much
    smoother, better-conditioned mock likelihood.
    """
    return [
        _save_toy_flow(e2e_temp_dir / f"mock_gw_event_{i}", seed=i, standardize=True)
        for i in range(2)
    ]


# ============================================================================
# CONFIG BUILDER FUNCTIONS
# ============================================================================


def build_prior_only_config(
    sampler_config: dict[str, Any], prior_file: Path, output_dir: Path
) -> dict[str, Any]:
    """Build a prior-only config (cheapest - no likelihood computation)."""
    return {
        "seed": 42,
        "dry_run": False,
        "validate_only": False,
        "eos": {
            "type": "metamodel",
            "nb_CSE": 0,
            **LIGHTWEIGHT_EOS,
        },
        "tov": {
            "type": "gr",
            **LIGHTWEIGHT_TOV,
        },
        "prior": {"specification_file": str(prior_file)},
        "likelihoods": [
            {"type": "constraints_eos", "enabled": True},
            {"type": "zero", "enabled": True},
        ],
        "sampler": {
            **sampler_config,
            "output_dir": str(output_dir),
            "n_eos_samples": 50,  # Very small for speed
        },
        "postprocessing": {"enabled": False},
    }


def build_chieft_config(
    sampler_config: dict[str, Any], prior_file: Path, output_dir: Path
) -> dict[str, Any]:
    """Build a chiEFT config (cheap but exercises real likelihood)."""
    return {
        "seed": 42,
        "dry_run": False,
        "validate_only": False,
        "eos": {
            "type": "metamodel_cse",
            "nb_CSE": 8,
            "nmax_nsat": 25.0,
            "crust_name": "DH",
            "ndat_metamodel": LIGHTWEIGHT_EOS["ndat_metamodel"],
        },
        "tov": {
            "type": "gr",
            **LIGHTWEIGHT_TOV,
        },
        "prior": {"specification_file": str(prior_file)},
        "likelihoods": [
            {"type": "constraints_eos", "enabled": True},
            {
                "type": "chieft",
                "enabled": True,
                "nb_n": 30,  # 100 -> 30 for speed
            },
        ],
        "sampler": {
            **sampler_config,
            "output_dir": str(output_dir),
            "n_eos_samples": 50,
        },
        "postprocessing": {"enabled": False},
    }


def build_chieft_gw_config(
    sampler_config: dict[str, Any],
    prior_file: Path,
    model_dirs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Build a chiEFT + 2 mock GW events config -- the "always-on" (chiEFT +
    EOS constraints) likelihood from build_chieft_config, plus a type: "gw"
    block for smc-pp/IBIS event assimilation to split off."""
    config = build_chieft_config(sampler_config, prior_file, output_dir)
    config["likelihoods"].append(
        {
            "type": "gw",
            "enabled": True,
            "events": [
                {"name": f"mock_gw_event_{i}", "nf_model_dir": str(d)}
                for i, d in enumerate(model_dirs)
            ],
            **GW_LIGHTWEIGHT,
        }
    )
    return config


def build_chieft_mock_mr_config(
    sampler_config: dict[str, Any], prior_file: Path, output_dir: Path
) -> dict[str, Any]:
    """chiEFT (+ EOS constraints) as background plus a mock_mr block of four
    observations, the event source of smc-pp."""
    config = build_chieft_config(sampler_config, prior_file, output_dir)
    observations = [
        {
            "name": f"MOCK{i}",
            "mean_mass": m,
            "mean_radius": r,
            "std_mass": 0.1,
            "std_radius": 0.5,
            "correlation": 0.0,
        }
        for i, (m, r) in enumerate([(1.2, 12.2), (1.4, 12.0), (1.6, 11.9), (1.8, 11.7)])
    ]
    json_file = output_dir / "mock_observations.json"
    json_file.write_text(json.dumps(observations))
    config["likelihoods"].append(
        {
            "type": "mock_mr",
            "enabled": True,
            "json_file": str(json_file),
            "N_masses_evaluation": 50,
        }
    )
    return config


def build_spectral_prior_only_config(
    sampler_config: dict[str, Any], prior_file: Path, output_dir: Path
) -> dict[str, Any]:
    """Build a spectral EOS prior-only config (cheapest spectral test).

    Uses constraints_gamma which is spectral-specific and exercises the
    n_gamma_violations key written by construct_eos inside jax.vmap.
    """
    return {
        "seed": 42,
        "dry_run": False,
        "validate_only": False,
        "eos": {
            "type": "spectral",
            "crust_name": "SLy",
            "n_points_high": 30,  # 500 -> 30 for speed
        },
        "tov": {
            "type": "gr",
            "min_nsat_TOV": 0.75,
            "ndat_TOV": 30,  # 100 -> 30
            "nb_masses": 20,  # 100 -> 20
        },
        "prior": {"specification_file": str(prior_file)},
        "likelihoods": [
            {"type": "constraints_eos", "enabled": True},
            {"type": "constraints_gamma", "enabled": True},
            {"type": "zero", "enabled": True},
        ],
        "sampler": {
            **sampler_config,
            "output_dir": str(output_dir),
            "n_eos_samples": 50,
        },
        "postprocessing": {"enabled": False},
    }


# ============================================================================
# SAMPLER CONFIG FIXTURES
# ============================================================================


@pytest.fixture
def smc_rw_prior_config(minimal_prior_file: Path, e2e_temp_dir: Path) -> dict[str, Any]:
    """SMC-RW config with prior-only likelihood."""
    sampler_config = {"type": "smc-rw", **SMC_RW_LIGHTWEIGHT}
    return build_prior_only_config(sampler_config, minimal_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_rw_chieft_config(chieft_prior_file: Path, e2e_temp_dir: Path) -> dict[str, Any]:
    """SMC-RW config with chiEFT likelihood."""
    sampler_config = {"type": "smc-rw", **SMC_RW_LIGHTWEIGHT}
    return build_chieft_config(sampler_config, chieft_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_rw_mistuned_fixed_sigma_config(
    minimal_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """SMC-RW config with a deliberately too-large fixed sigma (adaptive_step_size off)."""
    sampler_config = {
        "type": "smc-rw",
        **{**SMC_RW_LIGHTWEIGHT, "random_walk_sigma": 3.0},
    }
    return build_prior_only_config(sampler_config, minimal_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_rw_adaptive_step_size_config(
    minimal_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """SMC-RW config with adaptive step size on, same too-large starting sigma."""
    sampler_config = {
        "type": "smc-rw",
        **{
            **SMC_RW_LIGHTWEIGHT,
            "random_walk_sigma": 3.0,
            "adaptive_step_size": True,
            "target_acceptance_rate": 0.234,
            "n_pretune_steps": 10,
        },
    }
    return build_prior_only_config(sampler_config, minimal_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_rw_gw_config(
    chieft_prior_file: Path,
    mock_gw_events_model_dirs: list[Path],
    e2e_temp_dir: Path,
) -> dict[str, Any]:
    """SMC-RW config with chiEFT + 2 mock GW events, on the combined
    likelihood -- comparison baseline for the smc-pp/IBIS e2e test."""
    sampler_config = {"type": "smc-rw", **SMC_RW_GW_LIGHTWEIGHT}
    return build_chieft_gw_config(
        sampler_config, chieft_prior_file, mock_gw_events_model_dirs, e2e_temp_dir
    )


@pytest.fixture
def smc_pp_mock_mr_config(
    chieft_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """smc-pp with chiEFT as background and four mock M-R observations as events."""
    sampler_config = {"type": "smc-pp", **SMC_PP_LIGHTWEIGHT}
    return build_chieft_mock_mr_config(sampler_config, chieft_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_rw_mock_mr_config(
    chieft_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """smc-rw on the same likelihoods as smc_pp_mock_mr_config."""
    sampler_config = {"type": "smc-rw", **SMC_RW_GW_LIGHTWEIGHT}
    return build_chieft_mock_mr_config(sampler_config, chieft_prior_file, e2e_temp_dir)


@pytest.fixture
def smc_pp_config(
    chieft_prior_file: Path,
    mock_gw_events_model_dirs: list[Path],
    e2e_temp_dir: Path,
) -> dict[str, Any]:
    """smc-pp (IBIS) config with chiEFT (always-on) + 2 mock GW events
    (assimilated one at a time)."""
    sampler_config = {"type": "smc-pp", **SMC_PP_LIGHTWEIGHT}
    return build_chieft_gw_config(
        sampler_config, chieft_prior_file, mock_gw_events_model_dirs, e2e_temp_dir
    )


@pytest.fixture
def smc_rw_spectral_config(
    spectral_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """SMC-RW config with spectral EOS and prior-only likelihood."""
    sampler_config = {"type": "smc-rw", **SMC_RW_LIGHTWEIGHT}
    return build_spectral_prior_only_config(
        sampler_config, spectral_prior_file, e2e_temp_dir
    )


@pytest.fixture
def blackjax_ns_aw_spectral_config(
    spectral_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """BlackJAX NS-AW config with spectral EOS and prior-only likelihood."""
    sampler_config = {"type": "blackjax-ns-aw", **BLACKJAX_NS_AW_LIGHTWEIGHT}
    return build_spectral_prior_only_config(
        sampler_config, spectral_prior_file, e2e_temp_dir
    )


@pytest.fixture
def blackjax_ns_aw_prior_config(
    minimal_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """BlackJAX NS-AW config with prior-only likelihood."""
    sampler_config = {"type": "blackjax-ns-aw", **BLACKJAX_NS_AW_LIGHTWEIGHT}
    return build_prior_only_config(sampler_config, minimal_prior_file, e2e_temp_dir)


@pytest.fixture
def blackjax_ns_aw_chieft_config(
    chieft_prior_file: Path, e2e_temp_dir: Path
) -> dict[str, Any]:
    """BlackJAX NS-AW config with chiEFT likelihood."""
    sampler_config = {"type": "blackjax-ns-aw", **BLACKJAX_NS_AW_LIGHTWEIGHT}
    return build_chieft_config(sampler_config, chieft_prior_file, e2e_temp_dir)


# ============================================================================
# VALIDATION HELPERS
# ============================================================================


def validate_sampler_output(
    output: SamplerOutput, expected_params: list[str], min_samples: int = 10
) -> None:
    """Validate SamplerOutput structure and content.

    Parameters
    ----------
    output : SamplerOutput
        Output from sampler.get_sampler_output()
    expected_params : list[str]
        Parameter names expected in samples dict
    min_samples : int
        Minimum number of samples expected

    Raises
    ------
    AssertionError
        If validation fails
    """

    # Check type
    assert isinstance(
        output, SamplerOutput
    ), f"Expected SamplerOutput, got {type(output)}"

    # Check samples dict has expected parameters
    for param in expected_params:
        assert param in output.samples, f"Missing parameter: {param}"
        arr = output.samples[param]
        assert jnp.isfinite(arr).all(), f"Parameter {param} has non-finite values"
        assert len(arr) >= min_samples, f"Parameter {param} has only {len(arr)} samples"

    # Check log_prob
    assert output.log_prob is not None, "log_prob is None"
    assert (
        len(output.log_prob) >= min_samples
    ), f"log_prob has only {len(output.log_prob)} samples"
    # Note: log_prob can be -inf for rejected samples, so we check for NaN only
    assert not jnp.isnan(output.log_prob).any(), "log_prob contains NaN"

    # Check all sample arrays have same length
    first_param = list(output.samples.keys())[0]
    n_samples = len(output.samples[first_param])
    for param, arr in output.samples.items():
        assert (
            len(arr) == n_samples
        ), f"Sample length mismatch: {param} has {len(arr)}, expected {n_samples}"
    assert (
        len(output.log_prob) == n_samples
    ), f"log_prob length {len(output.log_prob)} != sample length {n_samples}"
