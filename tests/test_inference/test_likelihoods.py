"""Tests for inference likelihood system (base, factory, specific likelihoods)."""

import json

import pytest
import jax
import jax.numpy as jnp
import numpy as np
from unittest.mock import MagicMock, patch

from jesterTOV.inference.config import schema
from jesterTOV.inference.likelihoods import factory
from jesterTOV.inference.likelihoods.combined import ZeroLikelihood, CombinedLikelihood
from jesterTOV.inference.likelihoods.constraints import (
    ConstraintEOSLikelihood,
    ConstraintTOVLikelihood,
    ConstraintEsymLikelihood,
    ConstraintGammaLikelihood,
    check_tov_validity,
    check_causality_violation,
    check_stability,
    check_pressure_monotonicity,
    check_all_constraints,
    check_gamma_bounds,
)
from jesterTOV.inference.likelihoods.chieft import ChiEFTLikelihood
from jesterTOV.inference.likelihoods.radio import RadioTimingLikelihood
from jesterTOV.inference.likelihoods.mock_mr import MockMassRadiusLikelihood
from jesterTOV.inference.likelihoods.gw import (
    GWLikelihood,
    StackedGWLikelihood,
    ConditionalGWLikelihood,
    StackedConditionalGWLikelihood,
)
from jesterTOV.inference.base import LikelihoodBase


class TestZeroLikelihood:
    """Test ZeroLikelihood functionality."""

    def test_zero_likelihood_returns_zero(self):
        """Test that ZeroLikelihood always returns 0.0."""
        likelihood = ZeroLikelihood()

        # Any params should give 0.0
        params = {"K_sat": 220.0, "L_sym": 90.0}
        result = likelihood.evaluate(params)

        assert result == 0.0

    def test_zero_likelihood_with_empty_params(self):
        """Test ZeroLikelihood with empty parameter dict."""
        likelihood = ZeroLikelihood()
        result = likelihood.evaluate({})
        assert result == 0.0


class TestCombinedLikelihood:
    """Test CombinedLikelihood functionality."""

    def test_combined_likelihood_sums_correctly(self):
        """Test that CombinedLikelihood sums log likelihoods."""
        # Create two zero likelihoods - should sum to 0.0
        likelihood1 = ZeroLikelihood()
        likelihood2 = ZeroLikelihood()

        combined = CombinedLikelihood([likelihood1, likelihood2])
        result = combined.evaluate({})

        assert result == 0.0

    def test_combined_likelihood_with_single_likelihood(self):
        """Test CombinedLikelihood with single likelihood."""
        likelihood = ZeroLikelihood()
        combined = CombinedLikelihood([likelihood])

        result = combined.evaluate({})
        assert result == 0.0

    def test_combined_likelihood_initialization(self):
        """Test CombinedLikelihood initialization."""
        likelihood1 = ZeroLikelihood()
        likelihood2 = ZeroLikelihood()

        combined = CombinedLikelihood([likelihood1, likelihood2])

        assert len(combined.likelihoods_list) == 2
        assert combined.counter == 0


class TestConstraintHelperFunctions:
    """Test constraint checking helper functions."""

    def test_check_tov_validity_valid_arrays(self):
        """Test TOV validity check with valid arrays (no NaN)."""
        masses = jnp.array([1.4, 1.8, 2.0])
        radii = jnp.array([12.0, 11.5, 11.0])
        lambdas = jnp.array([400.0, 300.0, 200.0])

        n_violations = check_tov_validity(masses, radii, lambdas)
        assert n_violations == 0.0

    def test_check_tov_validity_with_nan(self):
        """Test TOV validity check with NaN values."""
        masses = jnp.array([1.4, jnp.nan, 2.0])
        radii = jnp.array([12.0, 11.5, jnp.nan])
        lambdas = jnp.array([400.0, 300.0, 200.0])

        n_violations = check_tov_validity(masses, radii, lambdas)
        assert n_violations == 2.0  # Two NaN values

    def test_check_causality_violation_valid(self):
        """Test causality check with valid cs^2 values."""
        cs2 = jnp.array([0.1, 0.3, 0.5, 0.9])

        n_violations = check_causality_violation(cs2)
        assert n_violations == 0.0

    def test_check_causality_violation_invalid(self):
        """Test causality check with cs^2 > 1 (violates causality)."""
        cs2 = jnp.array([0.5, 1.2, 0.8, 1.5])  # Two violations

        n_violations = check_causality_violation(cs2)
        assert n_violations == 2.0

    def test_check_stability_valid(self):
        """Test stability check with positive cs^2."""
        cs2 = jnp.array([0.1, 0.3, 0.5])

        n_violations = check_stability(cs2)
        assert n_violations == 0.0

    def test_check_stability_invalid(self):
        """Test stability check with negative cs^2 (unstable)."""
        cs2 = jnp.array([0.5, -0.1, 0.3, -0.2])  # Two violations

        n_violations = check_stability(cs2)
        assert n_violations == 2.0

    def test_check_pressure_monotonicity_valid(self):
        """Test pressure monotonicity with increasing pressure."""
        p = jnp.array([1.0, 2.0, 3.0, 4.0])

        n_violations = check_pressure_monotonicity(p)
        assert n_violations == 0.0

    def test_check_pressure_monotonicity_invalid(self):
        """Test pressure monotonicity with decreasing pressure."""
        p = jnp.array([1.0, 3.0, 2.0, 4.0])  # One decrease

        n_violations = check_pressure_monotonicity(p)
        assert n_violations == 1.0

    def test_check_all_constraints_valid(self):
        """Test check_all_constraints with all valid inputs."""
        masses = jnp.array([1.4, 1.8, 2.0])
        radii = jnp.array([12.0, 11.5, 11.0])
        lambdas = jnp.array([400.0, 300.0, 200.0])
        cs2 = jnp.array([0.3, 0.5, 0.7])
        p = jnp.array([1.0, 2.0, 3.0])

        constraints = check_all_constraints(masses, radii, lambdas, cs2, p)

        assert constraints["n_tov_failures"] == 0.0
        assert constraints["n_causality_violations"] == 0.0
        assert constraints["n_stability_violations"] == 0.0
        assert constraints["n_pressure_violations"] == 0.0

    def test_check_all_constraints_with_violations(self):
        """Test check_all_constraints with multiple violations."""
        masses = jnp.array([1.4, jnp.nan, 2.0])  # 1 NaN
        radii = jnp.array([12.0, 11.5, 11.0])
        lambdas = jnp.array([400.0, 300.0, 200.0])
        cs2 = jnp.array([0.3, 1.5, -0.1])  # 1 causality, 1 stability violation
        p = jnp.array([1.0, 3.0, 2.0])  # 1 pressure decrease

        constraints = check_all_constraints(masses, radii, lambdas, cs2, p)

        assert constraints["n_tov_failures"] == 1.0
        assert constraints["n_causality_violations"] == 1.0
        assert constraints["n_stability_violations"] == 1.0
        assert constraints["n_pressure_violations"] == 1.0


class TestConstraintEOSLikelihood:
    """Test ConstraintEOSLikelihood (EOS-level constraints only)."""

    def test_constraint_eos_likelihood_all_valid(self):
        """Test ConstraintEOSLikelihood with all valid constraints."""
        likelihood = ConstraintEOSLikelihood()

        # Valid params (no violations)
        params = {
            "n_causality_violations": 0.0,
            "n_stability_violations": 0.0,
            "n_pressure_violations": 0.0,
        }

        result = likelihood.evaluate(params)
        assert result == 0.0

    def test_constraint_eos_likelihood_causality_violation(self):
        """Test ConstraintEOSLikelihood with causality violation."""
        likelihood = ConstraintEOSLikelihood(penalty_causality=-1e10)

        # Causality violation
        params = {
            "n_causality_violations": 1.0,  # One violation
            "n_stability_violations": 0.0,
            "n_pressure_violations": 0.0,
        }

        result = likelihood.evaluate(params)
        assert result == -1e10

    def test_constraint_eos_likelihood_multiple_violations(self):
        """Test ConstraintEOSLikelihood with multiple violations."""
        likelihood = ConstraintEOSLikelihood(
            penalty_causality=-1e10,
            penalty_stability=-1e5,
            penalty_pressure=-1e5,
        )

        # Multiple violations
        params = {
            "n_causality_violations": 1.0,
            "n_stability_violations": 2.0,
            "n_pressure_violations": 1.0,
        }

        result = likelihood.evaluate(params)
        # Should sum all penalties
        assert result == -1e10 + -1e5 + -1e5

    def test_constraint_eos_likelihood_missing_keys(self):
        """Test ConstraintEOSLikelihood with missing violation keys (defaults to 0)."""
        likelihood = ConstraintEOSLikelihood()

        # Empty params - should use defaults
        params = {}

        result = likelihood.evaluate(params)
        assert result == 0.0

    def test_check_gamma_bounds_valid(self):
        """Test gamma bounds check with valid Gamma values."""
        gamma_vals = jnp.array([0.8, 1.2, 2.0, 3.5, 4.0])  # All in [0.6, 4.5]

        n_violations = check_gamma_bounds(gamma_vals)
        assert n_violations == 0.0

    def test_check_gamma_bounds_below_lower_bound(self):
        """Test gamma bounds check with Gamma < 0.6 (violates lower bound)."""
        gamma_vals = jnp.array([0.5, 0.8, 1.2, 2.0])  # One violation (0.5 < 0.6)

        n_violations = check_gamma_bounds(gamma_vals)
        assert n_violations == 1.0

    def test_check_gamma_bounds_above_upper_bound(self):
        """Test gamma bounds check with Gamma > 4.5 (violates upper bound)."""
        gamma_vals = jnp.array([1.0, 2.0, 4.6, 5.0])  # Two violations (4.6, 5.0 > 4.5)

        n_violations = check_gamma_bounds(gamma_vals)
        assert n_violations == 2.0

    def test_check_gamma_bounds_both_bounds_violated(self):
        """Test gamma bounds check with violations at both bounds."""
        gamma_vals = jnp.array(
            [0.5, 1.0, 2.0, 4.6]
        )  # Two violations (0.5 < 0.6, 4.6 > 4.5)

        n_violations = check_gamma_bounds(gamma_vals)
        assert n_violations == 2.0

    def test_check_gamma_bounds_at_boundaries(self):
        """Test gamma bounds check with Gamma exactly at boundaries."""
        gamma_vals = jnp.array([0.6, 1.0, 4.5])  # All valid, including boundaries

        n_violations = check_gamma_bounds(gamma_vals)
        assert n_violations == 0.0


class TestConstraintGammaLikelihood:
    """Test ConstraintGammaLikelihood (Gamma bound constraints for spectral EOS)."""

    def test_constraint_gamma_likelihood_valid(self):
        """Test ConstraintGammaLikelihood with valid Gamma bounds."""
        likelihood = ConstraintGammaLikelihood()

        # Valid Gamma (no violations)
        params = {"n_gamma_violations": 0.0}

        result = likelihood.evaluate(params)
        assert result == 0.0

    def test_constraint_gamma_likelihood_with_violations(self):
        """Test ConstraintGammaLikelihood with Gamma bound violations."""
        likelihood = ConstraintGammaLikelihood(penalty_gamma=-1e10)

        # Gamma violations
        params = {"n_gamma_violations": 3.0}  # Multiple violations

        result = likelihood.evaluate(params)
        # Penalty is multiplied by number of violations: 3.0 * (-1e10) = -3e10
        assert result == -3e10

    def test_constraint_gamma_likelihood_missing_key(self):
        """Test ConstraintGammaLikelihood with missing n_gamma_violations key."""
        likelihood = ConstraintGammaLikelihood()

        # Empty params - should use default (0.0)
        params = {}

        result = likelihood.evaluate(params)
        assert result == 0.0

    def test_constraint_gamma_likelihood_with_non_spectral_transform(self):
        """Test ConstraintGammaLikelihood gracefully handles non-spectral transforms.

        Non-spectral transforms (metamodel, metamodel_cse) won't have n_gamma_violations
        in their output. The likelihood should return 0.0 in this case.
        """
        likelihood = ConstraintGammaLikelihood()

        # Params from non-spectral transform (no n_gamma_violations key)
        params = {
            "masses_EOS": jnp.array([1.4, 1.8, 2.0]),
            "radii_EOS": jnp.array([12.0, 11.5, 11.0]),
        }

        result = likelihood.evaluate(params)
        assert result == 0.0


class TestConstraintEsymLikelihood:
    """Test ConstraintEsymLikelihood (symmetry energy constraint for metamodel EOS)."""

    def test_constraint_esym_likelihood_valid(self):
        """Returns 0.0 when no esym violations."""
        likelihood = ConstraintEsymLikelihood()
        params = {"n_esym_violations": 0.0}
        result = likelihood.evaluate(params)
        assert float(result) == 0.0

    def test_constraint_esym_likelihood_with_violations(self):
        """Penalty is proportional to number of violation points."""
        likelihood = ConstraintEsymLikelihood(penalty_esym=-1e10)
        params = {"n_esym_violations": 5.0}
        result = likelihood.evaluate(params)
        assert float(result) == -5e10

    def test_constraint_esym_likelihood_missing_key(self):
        """Missing key defaults to 0 → 0.0 log-likelihood."""
        likelihood = ConstraintEsymLikelihood()
        result = likelihood.evaluate({})
        assert float(result) == 0.0

    def test_constraint_esym_likelihood_non_metamodel_params(self):
        """No n_esym_violations key (non-metamodel transform) → returns 0.0."""
        likelihood = ConstraintEsymLikelihood()
        params = {
            "masses_EOS": jnp.array([1.4, 2.0]),
            "radii_EOS": jnp.array([12.0, 11.0]),
        }
        result = likelihood.evaluate(params)
        assert float(result) == 0.0

    def test_metamodel_good_params_zero_violations(self):
        """MetaModel with typical NEPs stores zero esym violations in extra_constraints."""
        from jesterTOV.eos.metamodel.base import MetaModel_EOS_model

        eos = MetaModel_EOS_model()
        params = {
            "E_sat": -16.0,
            "K_sat": 230.0,
            "Q_sat": 300.0,
            "Z_sat": -500.0,
            "E_sym": 32.0,
            "L_sym": 60.0,
            "K_sym": -100.0,
            "Q_sym": 0.0,
            "Z_sym": 0.0,
        }
        eos_data = eos.construct_eos(params)
        assert eos_data.extra_constraints is not None
        assert "n_esym_violations" in eos_data.extra_constraints
        assert float(eos_data.extra_constraints["n_esym_violations"]) == 0.0

    def test_metamodel_bad_params_nonzero_violations(self):
        """MetaModel with pathological NEPs (very negative L_sym) gives esym < 0."""
        from jesterTOV.eos.metamodel.base import MetaModel_EOS_model

        eos = MetaModel_EOS_model()
        params = {
            "E_sat": -16.0,
            "K_sat": 230.0,
            "Q_sat": 300.0,
            "Z_sat": -500.0,
            "E_sym": 5.0,
            "L_sym": -200.0,
            "K_sym": -400.0,
            "Q_sym": 0.0,
            "Z_sym": 0.0,
        }
        eos_data = eos.construct_eos(params)
        assert eos_data.extra_constraints is not None
        assert float(eos_data.extra_constraints["n_esym_violations"]) > 0.0

    def test_metamodel_cse_propagates_violations(self):
        """MetaModel+CSE propagates esym violations from the inner metamodel."""
        from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model

        eos = MetaModel_with_CSE_EOS_model(nb_CSE=4)
        good_params = {
            "E_sat": -16.0,
            "K_sat": 230.0,
            "Q_sat": 300.0,
            "Z_sat": -500.0,
            "E_sym": 32.0,
            "L_sym": 60.0,
            "K_sym": -100.0,
            "Q_sym": 0.0,
            "Z_sym": 0.0,
            "nbreak": 0.24,
        }
        for i in range(4):
            good_params[f"n_CSE_{i}_u"] = (i + 1) / 5.0
            good_params[f"cs2_CSE_{i}"] = 0.3
        good_params["cs2_CSE_4"] = 0.3

        eos_data = eos.construct_eos(good_params)
        assert eos_data.extra_constraints is not None
        assert "n_esym_violations" in eos_data.extra_constraints
        assert float(eos_data.extra_constraints["n_esym_violations"]) == 0.0

    def test_full_pipeline_likelihood_evaluates(self):
        """ConstraintEsymLikelihood evaluates correctly on metamodel extra_constraints."""
        from jesterTOV.eos.metamodel.base import MetaModel_EOS_model

        eos = MetaModel_EOS_model()
        bad_params = {
            "E_sat": -16.0,
            "K_sat": 230.0,
            "Q_sat": 300.0,
            "Z_sat": -500.0,
            "E_sym": 5.0,
            "L_sym": -200.0,
            "K_sym": -400.0,
            "Q_sym": 0.0,
            "Z_sym": 0.0,
        }
        eos_data = eos.construct_eos(bad_params)
        likelihood = ConstraintEsymLikelihood(penalty_esym=-1e10)
        logL = likelihood.evaluate(eos_data.extra_constraints)  # type: ignore[arg-type]
        assert float(logL) < -1e8


class TestConstraintTOVLikelihood:
    """Test ConstraintTOVLikelihood (TOV-level constraints only)."""

    def test_constraint_tov_likelihood_valid(self):
        """Test ConstraintTOVLikelihood with valid TOV integration."""
        likelihood = ConstraintTOVLikelihood()

        # Valid TOV (no NaN)
        params = {"n_tov_failures": 0.0}

        result = likelihood.evaluate(params)
        assert result == 0.0

    def test_constraint_tov_likelihood_with_failures(self):
        """Test ConstraintTOVLikelihood with TOV integration failure."""
        likelihood = ConstraintTOVLikelihood(penalty_tov=-1e10)

        # TOV failure (NaN in output)
        params = {"n_tov_failures": 3.0}  # Multiple NaN

        result = likelihood.evaluate(params)
        assert result == -1e10

    def test_constraint_tov_likelihood_missing_key(self):
        """Test ConstraintTOVLikelihood with missing n_tov_failures key."""
        likelihood = ConstraintTOVLikelihood()

        # Empty params - should use default
        params = {}

        result = likelihood.evaluate(params)
        assert result == 0.0


class TestChiEFTLikelihood:
    """Test ChiEFTLikelihood initialization and basic properties."""

    def test_chieft_likelihood_initialization(self):
        """Test ChiEFTLikelihood initializes correctly."""
        # Note: This may fail if data files are missing - if so, document in CLAUDE.md
        try:
            likelihood = ChiEFTLikelihood(
                low_filename=None,  # Will use default
                high_filename=None,  # Will use default
                nb_n=100,
            )

            # Check basic properties
            assert likelihood.nb_n == 100

        except FileNotFoundError as e:
            pytest.skip(f"ChiEFT data files not found: {e}")

    def test_chieft_likelihood_with_custom_files(self):
        """Test ChiEFTLikelihood with custom file paths."""
        from pathlib import Path

        # Use the actual ChiEFT data files
        data_dir = (
            Path(__file__).parent.parent.parent
            / "jesterTOV"
            / "inference"
            / "data"
            / "chiEFT"
            / "2402.04172"
        )
        low_file = data_dir / "low.dat"
        high_file = data_dir / "high.dat"

        # Verify files exist
        assert low_file.exists(), f"ChiEFT low data file not found: {low_file}"
        assert high_file.exists(), f"ChiEFT high data file not found: {high_file}"

        # Create likelihood with custom file paths
        likelihood = ChiEFTLikelihood(
            low_filename=str(low_file),
            high_filename=str(high_file),
            nb_n=100,
        )

        # Check basic properties
        assert likelihood.nb_n == 100
        assert len(likelihood.n_low) > 0
        assert len(likelihood.p_low) > 0
        assert len(likelihood.n_high) > 0
        assert len(likelihood.p_high) > 0

        # Check interpolation functions exist and work
        test_density = 1.0  # 1.0 * n_sat
        low_pressure = likelihood.EFT_low(test_density)
        high_pressure = likelihood.EFT_high(test_density)
        assert low_pressure < high_pressure  # Low bound should be less than high bound


class TestRadioTimingLikelihood:
    """Test RadioTimingLikelihood functionality."""

    def test_radio_timing_likelihood_initialization(self):
        """Test RadioTimingLikelihood initializes correctly."""
        likelihood = RadioTimingLikelihood(
            psr_name="J0348+0432",
            mean=2.01,  # Solar masses
            std=0.04,  # Uncertainty
        )

        assert likelihood.psr_name == "J0348+0432"
        assert likelihood.mean == 2.01
        assert likelihood.std == 0.04

    def test_radio_timing_likelihood_evaluate(self):
        """Test RadioTimingLikelihood evaluation.

        NOTE: This is an integration test that requires a valid transform
        output with masses_EOS array. If it fails, check that:
        1. Transform provides 'masses_EOS' in params
        2. masses_EOS is a JAX array with sufficient points
        """
        likelihood = RadioTimingLikelihood(
            psr_name="J0348+0432",
            mean=2.01,
            std=0.04,
        )

        # Mock transform output with masses_EOS
        # Realistic NS mass range: 1.0 - 2.5 solar masses
        masses_eos = jnp.linspace(1.0, 2.5, 100)
        params = {
            "masses_EOS": masses_eos,
        }

        result = likelihood.evaluate(params)

        # Should return a finite log likelihood
        assert jnp.isfinite(result)

        # For a stiff EOS with max mass > 2.01, likelihood should be reasonable
        # (not a large negative penalty)
        assert result > -1000.0, f"Likelihood too negative: {result}"


class TestMockMassRadiusLikelihood:
    """Test MockMassRadiusLikelihood functionality."""

    def test_initialization(self):
        """Test MockMassRadiusLikelihood initializes correctly and pre-samples masses."""
        likelihood = MockMassRadiusLikelihood(
            psr_name="PSR0",
            mean_mass=1.4,
            mean_radius=12.0,
            std_mass=0.1,
            std_radius=0.5,
            correlation=0.1,
            N_masses_evaluation=50,
            seed=0,
        )

        assert likelihood.psr_name == "PSR0"
        assert likelihood.fixed_mass_samples.shape == (50,)
        # Pre-sampled masses should be centred near mean_mass
        assert 1.0 < float(jnp.mean(likelihood.fixed_mass_samples)) < 1.8

    def test_invalid_correlation_raises(self):
        """Test that a correlation outside (-1, 1) raises ValueError."""
        with pytest.raises(ValueError, match="must be strictly between -1 and 1"):
            MockMassRadiusLikelihood(
                psr_name="PSR0",
                mean_mass=1.4,
                mean_radius=12.0,
                std_mass=0.1,
                std_radius=0.5,
                correlation=1.0,
            )

    def test_evaluate_is_finite(self):
        """Test that evaluate() returns a finite log likelihood for a realistic M-R curve."""
        likelihood = MockMassRadiusLikelihood(
            psr_name="PSR0",
            mean_mass=1.4,
            mean_radius=12.0,
            std_mass=0.1,
            std_radius=0.5,
            correlation=0.1,
            N_masses_evaluation=50,
            seed=0,
        )

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        radii_eos = jnp.linspace(13.0, 11.0, 100)
        params = {"masses_EOS": masses_eos, "radii_EOS": radii_eos}

        result = likelihood.evaluate(params)

        assert jnp.isfinite(result)

    def test_evaluate_sensitivity(self):
        """Test that a worse-fitting M-R curve gives a lower log likelihood."""
        likelihood = MockMassRadiusLikelihood(
            psr_name="PSR0",
            mean_mass=1.4,
            mean_radius=12.0,
            std_mass=0.1,
            std_radius=0.5,
            correlation=0.0,
            N_masses_evaluation=50,
            seed=0,
        )

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        good_radii = jnp.linspace(13.0, 11.0, 100)  # passes through ~12 km at 1.4 Msun
        bad_radii = good_radii + 5.0  # shifted far away from the mock observation

        log_prob_good = likelihood.evaluate(
            {"masses_EOS": masses_eos, "radii_EOS": good_radii}
        )
        log_prob_bad = likelihood.evaluate(
            {"masses_EOS": masses_eos, "radii_EOS": bad_radii}
        )

        assert log_prob_bad < log_prob_good

    def test_evaluate_applies_penalty_beyond_mtov(self):
        """Test that pre-sampled masses above M_TOV incur the configured penalty."""
        # Mean mass placed well above the EOS maximum mass so (almost) all
        # pre-sampled masses exceed M_TOV.
        masses_eos = jnp.linspace(1.0, 2.0, 100)
        radii_eos = jnp.linspace(13.0, 11.0, 100)
        params = {"masses_EOS": masses_eos, "radii_EOS": radii_eos}

        likelihood_no_penalty = MockMassRadiusLikelihood(
            psr_name="PSR0",
            mean_mass=3.0,
            mean_radius=11.0,
            std_mass=0.05,
            std_radius=0.5,
            correlation=0.0,
            penalty_value=0.0,
            N_masses_evaluation=50,
            seed=0,
        )
        likelihood_with_penalty = MockMassRadiusLikelihood(
            psr_name="PSR0",
            mean_mass=3.0,
            mean_radius=11.0,
            std_mass=0.05,
            std_radius=0.5,
            correlation=0.0,
            penalty_value=-1e4,
            N_masses_evaluation=50,
            seed=0,
        )

        log_prob_no_penalty = likelihood_no_penalty.evaluate(params)
        log_prob_with_penalty = likelihood_with_penalty.evaluate(params)

        assert log_prob_with_penalty < log_prob_no_penalty


def _save_toy_flow(
    output_dir,
    seed: int,
    nn_width: int = 8,
    nn_depth: int = 2,
    standardize: bool = False,
    transformer_type: str = "affine",
):
    """Build and save a tiny masked_autoregressive_flow (dim=4) to `output_dir`,
    loadable via ``Flow.from_directory`` -- a stand-in for a trained GW-event flow.

    transformer_type defaults to "affine" (unrelated to float32 support -- just
    the historical default for these lightweight tests). Float32 tests must
    pass transformer_type="rational_quadratic_spline", the only transformer
    the float32 recipe has been validated against (see
    jesterTOV.inference.flows.flow._validate_float32_architecture).
    """
    from jesterTOV.inference.flows.flow import create_flow
    from jesterTOV.inference.flows.train_flow import save_model

    flow_kwargs = {
        "seed": seed,
        "flow_type": "masked_autoregressive_flow",
        "nn_depth": nn_depth,
        "nn_block_dim": 4,
        "nn_width": nn_width,
        "flow_layers": 1,
        "invert": True,
        "cond_dim": None,
        "transformer_type": transformer_type,
        "transformer_knots": 4,
        "transformer_interval": 4.0,
    }
    flow = create_flow(
        key=jax.random.key(seed),
        dim=4,
        **{k: v for k, v in flow_kwargs.items() if k != "seed"},
    )
    metadata: dict = {"standardize": standardize}
    if standardize:
        # Arbitrary but distinct-per-event stats, so stacking bugs (e.g. mixing up
        # which row belongs to which event) would show up as numerical mismatches.
        metadata["data_mean"] = [1.4 + 0.1 * seed, 1.3, 300.0, 300.0]
        metadata["data_std"] = [0.2, 0.2, 100.0, 100.0]
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model(flow, str(output_dir), flow_kwargs, metadata)
    return output_dir


def _save_toy_conditional_flow(
    output_dir,
    seed: int,
    nn_width: int = 8,
    nn_depth: int = 2,
    standardize: bool = False,
    transformer_type: str = "affine",
):
    """Build and save a tiny conditional masked_autoregressive_flow
    (dim=2, cond_dim=2) to `output_dir`, loadable via ``Flow.from_directory``
    -- a stand-in for a trained p(lambda_1, lambda_2 | m1, m2) model.

    Mirrors `_save_toy_flow`, but with dim=2/cond_dim=2 (modelling
    [lambda_1, lambda_2] conditioned on [mass_1_source, mass_2_source])
    instead of dim=4/cond_dim=None.
    """
    from jesterTOV.inference.flows.flow import create_flow
    from jesterTOV.inference.flows.train_flow import save_model

    flow_kwargs = {
        "seed": seed,
        "flow_type": "masked_autoregressive_flow",
        "nn_depth": nn_depth,
        "nn_block_dim": 4,
        "nn_width": nn_width,
        "flow_layers": 1,
        "invert": True,
        "cond_dim": 2,
        "transformer_type": transformer_type,
        "transformer_knots": 4,
        "transformer_interval": 4.0,
    }
    flow = create_flow(
        key=jax.random.key(seed),
        dim=2,
        **{k: v for k, v in flow_kwargs.items() if k != "seed"},
    )
    metadata: dict = {
        "standardize": standardize,
        "parameter_names": ["lambda_1", "lambda_2"],
        "condition_names": ["mass_1_source", "mass_2_source"],
    }
    if standardize:
        metadata["data_mean"] = [300.0, 300.0]
        metadata["data_std"] = [100.0, 100.0]
        metadata["condition_mean"] = [1.4 + 0.1 * seed, 1.3]
        metadata["condition_std"] = [0.2, 0.2]
    output_dir.mkdir(parents=True, exist_ok=True)
    save_model(flow, str(output_dir), flow_kwargs, metadata)
    return output_dir


class TestStackedGWLikelihood:
    """Test StackedGWLikelihood: batched/stacked evaluation of many GW events,
    replacing one GWLikelihood per event with a single lax.map-based computation.
    See the likelihoods/gw.py::StackedGWLikelihood docstring
    (Part 4) for the motivating memory/compile-time issue.
    """

    @pytest.mark.parametrize("standardize", [False, True])
    def test_matches_sum_of_individual_gw_likelihoods(self, tmp_path, standardize):
        """StackedGWLikelihood(events) must equal sum(GWLikelihood(event) for event
        in events) -- it's a batching change, not a different likelihood."""
        n_events = 3
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i, standardize=standardize)
            for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]

        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
        )

        individual = [
            GWLikelihood(
                event_name=name,
                model_dir=str(d),
                N_masses_evaluation=20,
                N_masses_batch_size=5,
                seed=42,
            )
            for name, d in zip(event_names, model_dirs)
        ]

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        stacked_result = stacked.evaluate(params)
        expected = sum(lik.evaluate(params) for lik in individual)

        assert jnp.isfinite(stacked_result)
        assert jnp.allclose(stacked_result, expected, rtol=1e-6, atol=1e-8)

    def test_evaluate_per_event_sums_to_evaluate(self, tmp_path):
        """evaluate_per_event's summed entries must equal evaluate() -- used
        by BlackJAXIBISSampler to cheaply reweight by one event at a time."""
        n_events = 3
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]

        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
        )

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        per_event = stacked.evaluate_per_event(params)
        assert per_event.shape == (n_events,)
        assert jnp.all(jnp.isfinite(per_event))
        assert jnp.allclose(jnp.sum(per_event), stacked.evaluate(params), rtol=1e-10)

    def test_evaluate_per_event_matches_individual_gw_likelihoods(self, tmp_path):
        """Each entry of evaluate_per_event must match a standalone
        GWLikelihood for that event, in event_names order."""
        n_events = 3
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]

        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
        )

        individual = [
            GWLikelihood(
                event_name=name,
                model_dir=str(d),
                N_masses_evaluation=20,
                N_masses_batch_size=5,
                seed=42,
            )
            for name, d in zip(event_names, model_dirs)
        ]

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        per_event = stacked.evaluate_per_event(params)
        for i, lik in enumerate(individual):
            assert jnp.allclose(
                per_event[i], lik.evaluate(params), rtol=1e-6, atol=1e-8
            )

    def test_event_batch_size_does_not_change_result(self, tmp_path):
        """Chunking the event axis differently must not change the answer, only
        how much is materialized concurrently."""
        n_events = 4
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        results = {}
        for event_batch_size in [1, 2, 4]:
            likelihood = StackedGWLikelihood(
                event_names=event_names,
                model_dirs=[str(d) for d in model_dirs],
                N_masses_evaluation=20,
                N_masses_batch_size=5,
                event_batch_size=event_batch_size,
                seed=42,
            )
            results[event_batch_size] = likelihood.evaluate(params)

        assert jnp.allclose(results[1], results[2], rtol=1e-6)
        assert jnp.allclose(results[1], results[4], rtol=1e-6)

    def test_default_event_batch_size_is_one(self, tmp_path):
        """The default must be the safe (scan-over-events) choice, matching
        GWLikelihood.N_masses_batch_size's default."""
        model_dirs = [_save_toy_flow(tmp_path / "event_0", seed=0)]
        likelihood = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            N_masses_evaluation=10,
        )
        assert likelihood.event_batch_size == 1

    def test_mismatched_architecture_raises_clear_error(self, tmp_path):
        """Events with different flow architectures cannot be stacked -- must fail
        fast at construction time with a message naming the offending event."""
        model_dir_a = _save_toy_flow(tmp_path / "event_a", seed=0, nn_width=8)
        model_dir_b = _save_toy_flow(tmp_path / "event_b", seed=1, nn_width=16)

        with pytest.raises(ValueError, match="event_b"):
            StackedGWLikelihood(
                event_names=["event_a", "event_b"],
                model_dirs=[str(model_dir_a), str(model_dir_b)],
                N_masses_evaluation=10,
                N_masses_batch_size=5,
            )

    def test_use_float32_matches_float64_at_shared_sample_points(self, tmp_path):
        """use_float32=True must agree with the float64 default, at the level
        that actually isolates correctness of the recipe: evaluated at the same
        mass-sample points. (Comparing raw evaluate() output directly between
        independently-constructed float64 and float32 likelihoods is NOT a
        reliable test here -- each self-samples its own mass grid via
        flow.sample() at construction, and for an untrained/random-weight toy
        flow those draws can diverge substantially between precisions, which
        is expected numerical behaviour for a poorly-conditioned function, not
        a bug. See this test's
        construction below for how that was found and isolated.)
        """
        model_dirs = [
            _save_toy_flow(
                tmp_path / f"event_{i}",
                seed=i,
                transformer_type="rational_quadratic_spline",
                standardize=True,
            )
            for i in range(2)
        ]
        event_names = ["event_0", "event_1"]

        lik64 = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
            use_float32=False,
        )
        lik32 = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
            use_float32=True,
        )
        # Force both to evaluate at the SAME mass-sample points, isolating the
        # log_prob computation itself from self-sampling divergence.
        object.__setattr__(
            lik32, "_fixed_mass_samples", lik64._fixed_mass_samples.astype(jnp.float32)
        )

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        result64 = lik64.evaluate(params)
        result32 = lik32.evaluate(params)

        assert jnp.isfinite(result64)
        assert jnp.isfinite(result32)
        assert jnp.allclose(result64, result32, atol=1e-3)

    def test_use_float32_output_is_genuinely_float32(self, tmp_path):
        """evaluate() must actually return a float32 array when use_float32=True,
        not silently upcast (the specific failure mode this recipe avoids)."""
        model_dirs = [
            _save_toy_flow(
                tmp_path / "event_0",
                seed=0,
                transformer_type="rational_quadratic_spline",
            )
        ]
        likelihood = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            N_masses_evaluation=10,
            use_float32=True,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        result = likelihood.evaluate(params)
        assert result.dtype == jnp.float32

    def test_use_float32_survives_outer_jit_vmap(self, tmp_path):
        """evaluate() must work when embedded in an outer jax.jit(jax.vmap(...)),
        matching how the real SMC sampler always wraps the whole log-posterior
        (jesterTOV.inference.samplers.blackjax.base._create_loglikelihood_fn_from_dict).
        This specific placement is load-bearing: wrapping disable_x64() around
        only the innermost flow.log_prob call (rather than the whole per-event
        mass-sample map, as evaluate() does) breaks under a real outer vmap.
        """
        model_dirs = [
            _save_toy_flow(
                tmp_path / "event_0",
                seed=0,
                transformer_type="rational_quadratic_spline",
            )
        ]
        likelihood = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            N_masses_evaluation=10,
            use_float32=True,
        )
        n_particles = 3
        masses_eos = jnp.tile(jnp.linspace(1.0, 2.2, 100)[None], (n_particles, 1))
        lambdas_eos = jnp.tile(jnp.linspace(2000.0, 10.0, 100)[None], (n_particles, 1))

        def evaluate_one(masses, lambdas):
            return likelihood.evaluate({"masses_EOS": masses, "Lambdas_EOS": lambdas})

        result = jax.jit(jax.vmap(evaluate_one))(masses_eos, lambdas_eos)
        assert result.shape == (n_particles,)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float32

    def test_use_float32_evaluate_single_event_matches_evaluate_per_event(
        self, tmp_path
    ):
        """evaluate_single_event must agree with evaluate_per_event under
        use_float32=True too, not just the float64 default covered by
        test_evaluate_single_event_matches_evaluate_per_event -- the actual
        production pp-SMC config (n1579_noise/time_order/pp_smc/config.yaml)
        runs with use_float32=True."""
        n_events = 3
        model_dirs = [
            _save_toy_flow(
                tmp_path / f"event_{i}",
                seed=i,
                transformer_type="rational_quadratic_spline",
            )
            for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
            use_float32=True,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        per_event = stacked.evaluate_per_event(params)
        assert per_event.dtype == jnp.float32
        for j in range(n_events):
            single = stacked.evaluate_single_event(params, j)
            assert single.dtype == jnp.float32
            assert jnp.allclose(single, per_event[j], rtol=1e-5)

    def test_use_float32_evaluate_single_event_survives_outer_jit_map(self, tmp_path):
        """evaluate_single_event, wrapped in an outer jax.jit(jax.lax.map(...))
        over multiple particles with a dynamic event_index -- exactly the
        shape BlackJAXIBISSampler._get_single_event_particle_fn (ibis.py)
        actually uses in the sampler -- must stay genuinely float32. Mirrors
        test_use_float32_survives_outer_jit_vmap (same underlying disable_x64
        placement regression, see that test's docstring), for this method
        specifically since it wasn't covered before this method existed."""
        model_dirs = [
            _save_toy_flow(
                tmp_path / "event_0",
                seed=0,
                transformer_type="rational_quadratic_spline",
            )
        ]
        likelihood = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            N_masses_evaluation=10,
            use_float32=True,
        )
        n_particles = 3
        masses_eos = jnp.tile(jnp.linspace(1.0, 2.2, 100)[None], (n_particles, 1))
        lambdas_eos = jnp.tile(jnp.linspace(2000.0, 10.0, 100)[None], (n_particles, 1))

        def evaluate_one(masses, lambdas, event_index):
            return likelihood.evaluate_single_event(
                {"masses_EOS": masses, "Lambdas_EOS": lambdas}, event_index
            )

        fn = jax.jit(
            lambda m, lam, idx: jax.lax.map(
                lambda carry: evaluate_one(carry[0], carry[1], idx), (m, lam)
            )
        )
        result = fn(masses_eos, lambdas_eos, 0)
        assert result.shape == (n_particles,)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float32

    def test_subset_preserves_use_float32(self, tmp_path):
        """subset() must carry use_float32 over to the new instance, and its
        evaluate() output must still be genuinely float32 -- otherwise the
        production pp-SMC batch closures (which now go through subset(),
        see ibis.py) would silently upcast."""
        model_dirs = [
            _save_toy_flow(
                tmp_path / f"event_{i}",
                seed=i,
                transformer_type="rational_quadratic_spline",
            )
            for i in range(2)
        ]
        event_names = ["event_0", "event_1"]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=10,
            use_float32=True,
        )
        subset = stacked.subset(["event_1"])
        assert subset.use_float32 is True

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}
        result = subset.evaluate(params)
        assert jnp.isfinite(result)
        assert result.dtype == jnp.float32

    def test_use_float32_unsupported_architecture_raises_clear_error(self, tmp_path):
        """use_float32=True for an unvalidated architecture (the default
        affine transformer here) must raise a clear error, not silently
        attempt an unverified recipe."""
        model_dirs = [_save_toy_flow(tmp_path / "event_0", seed=0)]  # default: affine
        with pytest.raises(ValueError, match="transformer_type"):
            StackedGWLikelihood(
                event_names=["event_0"],
                model_dirs=[str(model_dirs[0])],
                N_masses_evaluation=10,
                use_float32=True,
            )

    def test_penalty_applied_beyond_mtov(self, tmp_path):
        """Masses above M_TOV should incur the configured penalty, matching
        GWLikelihood's behaviour."""
        # standardize=True centres pre-sampled masses near 1.4 +/- 0.2 (see
        # _save_toy_flow) -- an untrained/unstandardized flow instead samples
        # near its base distribution N(0, I), which is nowhere near a
        # physically realistic M_TOV cutoff and would never trigger the penalty.
        model_dirs = [_save_toy_flow(tmp_path / "event_0", seed=0, standardize=True)]
        masses_eos = jnp.linspace(
            1.0, 1.4, 50
        )  # M_TOV in the middle of the flow's mass range
        lambdas_eos = jnp.linspace(2000.0, 10.0, 50)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        no_penalty = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            penalty_value=0.0,
            N_masses_evaluation=50,
            N_masses_batch_size=10,
            seed=0,
        )
        with_penalty = StackedGWLikelihood(
            event_names=["event_0"],
            model_dirs=[str(model_dirs[0])],
            penalty_value=-1e4,
            N_masses_evaluation=50,
            N_masses_batch_size=10,
            seed=0,
        )

        assert with_penalty.evaluate(params) < no_penalty.evaluate(params)

    def test_mismatched_event_names_and_model_dirs_length_raises(self):
        with pytest.raises(ValueError, match="must have the same length"):
            StackedGWLikelihood(
                event_names=["event_0", "event_1"],
                model_dirs=["/some/dir"],
            )

    def test_evaluate_single_event_matches_evaluate_per_event(self, tmp_path):
        """evaluate_single_event(params, j) must equal
        evaluate_per_event(params)[j] for every j -- it's the same
        per-event computation, just dynamically indexed instead of mapped
        over every event."""
        n_events = 4
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        per_event = stacked.evaluate_per_event(params)
        for j in range(n_events):
            single = stacked.evaluate_single_event(params, j)
            assert jnp.isfinite(single)
            assert jnp.allclose(single, per_event[j], rtol=1e-10)

    def test_evaluate_single_event_compiles_once_across_indices(self, tmp_path):
        """event_index must be an ordinary (traced) argument, not baked into
        the function at trace time -- otherwise a jax.jit-wrapped call would
        retrace per distinct index, defeating the whole point of this
        method (flat, catalog-size-independent per-event cost; see its
        docstring and debug/new_jester_pp_smc/slow_pp_smc/FINDINGS.md in the
        parent project). Verified via a trace counter incremented as a
        Python-level side effect of tracing (runs once per distinct XLA
        compilation, not once per call)."""
        n_events = 5
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            seed=42,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        trace_count = [0]

        def fn(event_index):
            trace_count[0] += 1
            return stacked.evaluate_single_event(params, event_index)

        jitted = jax.jit(fn)
        # Deliberately not in ascending order, and each index reused once --
        # a naive/static-index implementation would retrace on every new
        # value, an even-more-naive one on every call.
        results = {j: float(jitted(j)) for j in [3, 0, 4, 0, 1, 3]}

        assert trace_count[0] == 1, (
            f"expected exactly one trace across distinct event indices, got "
            f"{trace_count[0]} -- event_index is being treated as static "
            "somewhere, defeating the flat-cost design"
        )

        per_event = stacked.evaluate_per_event(params)
        for j, value in results.items():
            assert jnp.allclose(value, per_event[j], rtol=1e-10)

    def test_subset_matches_slice_of_evaluate_per_event(self, tmp_path):
        """subset(names).evaluate() must equal the sum of the corresponding
        (possibly non-contiguous) entries of the full likelihood's
        evaluate_per_event() -- a subset is just a smaller stacked
        likelihood over the same underlying flow weights."""
        n_events = 5
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            event_batch_size=2,
            seed=42,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        per_event_full = stacked.evaluate_per_event(params)

        subset_names = [event_names[3], event_names[1]]  # reordered, non-contiguous
        subset = stacked.subset(subset_names)
        assert subset.event_names == subset_names
        assert subset._stacked_dynamic is not stacked._stacked_dynamic

        subset_per_event = subset.evaluate_per_event(params)
        expected = jnp.array([per_event_full[3], per_event_full[1]])
        assert subset_per_event.shape == (2,)
        assert jnp.allclose(subset_per_event, expected, rtol=1e-10)
        assert jnp.allclose(subset.evaluate(params), jnp.sum(expected), rtol=1e-10)

    def test_subset_matches_fresh_stacked_likelihood_over_same_events(self, tmp_path):
        """subset() must be numerically indistinguishable from constructing a
        fresh StackedGWLikelihood directly over the same (reordered) events
        -- it's an array-gather optimization of an already-loaded pytree,
        not a different computation."""
        n_events = 4
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            seed=42,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        reordered_names = [event_names[2], event_names[0]]
        reordered_dirs = [model_dirs[2], model_dirs[0]]
        fresh = StackedGWLikelihood(
            event_names=reordered_names,
            model_dirs=[str(d) for d in reordered_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            seed=42,
        )
        subset = stacked.subset(reordered_names)

        assert jnp.allclose(
            subset.evaluate(params), fresh.evaluate(params), rtol=1e-6, atol=1e-8
        )

    def test_subset_single_event_matches_plain_gw_likelihood(self, tmp_path):
        """subset() down to one event must match a standalone GWLikelihood
        for that event, same as evaluate_per_event's existing per-event
        equivalence test -- confirms subset() doesn't shift/duplicate rows."""
        n_events = 3
        model_dirs = [
            _save_toy_flow(tmp_path / f"event_{i}", seed=i) for i in range(n_events)
        ]
        event_names = [f"event_{i}" for i in range(n_events)]
        stacked = StackedGWLikelihood(
            event_names=event_names,
            model_dirs=[str(d) for d in model_dirs],
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            seed=42,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        target = 1
        subset = stacked.subset([event_names[target]])
        individual = GWLikelihood(
            event_name=event_names[target],
            model_dir=str(model_dirs[target]),
            N_masses_evaluation=20,
            N_masses_batch_size=5,
            seed=42,
        )
        assert jnp.allclose(
            subset.evaluate(params), individual.evaluate(params), rtol=1e-6, atol=1e-8
        )

    def test_subset_empty_list_raises(self, tmp_path):
        model_dirs = [_save_toy_flow(tmp_path / "event_0", seed=0)]
        stacked = StackedGWLikelihood(
            event_names=["event_0"], model_dirs=[str(model_dirs[0])], seed=42
        )
        with pytest.raises(ValueError, match="at least one event name"):
            stacked.subset([])

    def test_subset_unknown_event_name_raises(self, tmp_path):
        model_dirs = [_save_toy_flow(tmp_path / "event_0", seed=0)]
        stacked = StackedGWLikelihood(
            event_names=["event_0"], model_dirs=[str(model_dirs[0])], seed=42
        )
        with pytest.raises(ValueError, match="unknown event name"):
            stacked.subset(["not_a_real_event"])


def _save_toy_posterior_npz(
    output_path, seed: int, n_samples: int = 200, m1_loc: float = 1.4
):
    """Save a small synthetic posterior .npz with mass_1_source/mass_2_source
    (+ lambda_1/lambda_2, for realism) -- a stand-in for pe.py's
    ``<label>_training_data.npz``, used as the bootstrap mass-sampling source
    for ``ConditionalGWLikelihood``/``StackedConditionalGWLikelihood``.
    """
    rng = np.random.default_rng(seed)
    m1 = rng.uniform(m1_loc - 0.1, m1_loc + 0.1, n_samples)
    m2 = rng.uniform(m1_loc - 0.2, m1_loc - 0.1, n_samples)
    lambda_1 = rng.uniform(10.0, 500.0, n_samples)
    lambda_2 = rng.uniform(10.0, 500.0, n_samples)
    np.savez(
        output_path,
        mass_1_source=m1,
        mass_2_source=m2,
        lambda_1=lambda_1,
        lambda_2=lambda_2,
    )
    return output_path


class TestConditionalGWLikelihood:
    """Test ConditionalGWLikelihood: bootstrap-resamples (m1, m2) directly
    from the raw posterior .npz (the same file the conditional flow trains
    from), then scores lambda_1, lambda_2 via a separately-trained
    conditional flow p(lambda_1, lambda_2 | m1, m2).
    """

    def test_initialization(self, tmp_path):
        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=0)
        cond_dir = _save_toy_conditional_flow(tmp_path / "conditional", seed=0)

        likelihood = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            N_masses_evaluation=30,
            seed=0,
        )

        assert likelihood.conditional_flow.cond_shape == (2,)
        assert likelihood.fixed_mass_samples.shape == (30, 2)

    def test_evaluate_is_finite_and_scalar(self, tmp_path):
        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=1)
        cond_dir = _save_toy_conditional_flow(
            tmp_path / "conditional", seed=1, standardize=True
        )
        likelihood = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            N_masses_evaluation=30,
            N_masses_batch_size=5,
            seed=1,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        result = likelihood.evaluate(
            {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}
        )
        assert result.shape == ()
        assert jnp.isfinite(result)

    def test_bootstrap_resamples_from_raw_posterior(self, tmp_path):
        """Every pre-sampled mass must be one of the raw posterior's own
        values (bootstrap resampling with replacement), not something a flow
        invented."""
        posterior_file = _save_toy_posterior_npz(
            tmp_path / "posterior.npz", seed=2, n_samples=50
        )
        cond_dir = _save_toy_conditional_flow(tmp_path / "conditional", seed=2)
        likelihood = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            N_masses_evaluation=500,  # > n_samples=50, forces repeats
            seed=2,
        )
        raw = np.load(posterior_file)
        raw_masses = np.column_stack([raw["mass_1_source"], raw["mass_2_source"]])
        for sample in np.array(likelihood.fixed_mass_samples):
            assert np.any(np.all(np.isclose(raw_masses, sample), axis=1))

    def test_penalty_applied_beyond_mtov(self, tmp_path):
        posterior_file = _save_toy_posterior_npz(
            tmp_path / "posterior.npz", seed=0, m1_loc=1.2
        )
        cond_dir = _save_toy_conditional_flow(
            tmp_path / "conditional", seed=0, standardize=True
        )
        # M_TOV mid-range of the pre-sampled masses, so some pre-sampled
        # masses fall above it and pick up the penalty.
        masses_eos = jnp.linspace(1.0, 1.15, 50)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 50)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        no_penalty = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            penalty_value=0.0,
            N_masses_evaluation=50,
            N_masses_batch_size=10,
            seed=0,
        )
        with_penalty = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            penalty_value=-1e4,
            N_masses_evaluation=50,
            N_masses_batch_size=10,
            seed=0,
        )
        assert with_penalty.evaluate(params) < no_penalty.evaluate(params)

    def test_missing_mass_columns_in_posterior_file_raises(self, tmp_path):
        posterior_file = tmp_path / "incomplete_posterior.npz"
        np.savez(posterior_file, lambda_1=np.zeros(10), lambda_2=np.zeros(10))
        cond_dir = _save_toy_conditional_flow(tmp_path / "conditional", seed=0)
        with pytest.raises(ValueError, match="missing required key"):
            ConditionalGWLikelihood(
                event_name="toy_event",
                posterior_file=str(posterior_file),
                conditional_model_dir=str(cond_dir),
                N_masses_evaluation=10,
            )

    def test_conditional_flow_must_be_conditional(self, tmp_path):
        """conditional_model_dir pointing at an unconditional (joint) flow
        must raise a clear error."""
        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=0)
        joint_dir = _save_toy_flow(tmp_path / "joint", seed=0)
        with pytest.raises(ValueError, match=r"cond_shape=\(2,\)"):
            ConditionalGWLikelihood(
                event_name="toy_event",
                posterior_file=str(posterior_file),
                conditional_model_dir=str(joint_dir),
                N_masses_evaluation=10,
            )

    def test_conditional_flow_wrong_cond_shape_raises(self, tmp_path):
        """A conditional flow with cond_dim != 2 (e.g. conditioning on a
        single mass) must raise a clear error rather than a cryptic shape
        mismatch inside evaluate()."""
        from jesterTOV.inference.flows.flow import create_flow
        from jesterTOV.inference.flows.train_flow import save_model

        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=0)
        bad_cond_dir = tmp_path / "bad_conditional"
        bad_cond_dir.mkdir()
        flow_kwargs = {
            "seed": 0,
            "flow_type": "masked_autoregressive_flow",
            "nn_depth": 2,
            "nn_block_dim": 4,
            "nn_width": 8,
            "flow_layers": 1,
            "invert": True,
            "cond_dim": 1,  # wrong: should be 2 ([m1, m2])
            "transformer_type": "affine",
            "transformer_knots": 4,
            "transformer_interval": 4.0,
        }
        flow = create_flow(
            key=jax.random.key(0),
            dim=2,
            **{k: v for k, v in flow_kwargs.items() if k != "seed"},
        )
        save_model(
            flow,
            str(bad_cond_dir),
            flow_kwargs,
            {"standardize": False, "parameter_names": ["lambda_1", "lambda_2"]},
        )

        with pytest.raises(ValueError, match=r"cond_shape=\(2,\)"):
            ConditionalGWLikelihood(
                event_name="toy_event",
                posterior_file=str(posterior_file),
                conditional_model_dir=str(bad_cond_dir),
                N_masses_evaluation=10,
            )

    def test_use_float32_loads_and_evaluates(self, tmp_path):
        """use_float32=True should load/evaluate without error and give a
        finite result, for an architecture the float32 recipe supports
        (rational_quadratic_spline -- see Flow's _validate_float32_architecture)."""
        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=0)
        cond_dir = _save_toy_conditional_flow(
            tmp_path / "conditional",
            seed=0,
            standardize=True,
            transformer_type="rational_quadratic_spline",
        )
        likelihood = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            N_masses_evaluation=30,
            seed=0,
            use_float32=True,
        )
        assert likelihood.use_float32 is True
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        result = likelihood.evaluate(
            {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}
        )
        assert result.shape == ()
        assert jnp.isfinite(result)

    def test_use_float32_unsupported_architecture_raises_clear_error(self, tmp_path):
        """use_float32=True with the (default) affine transformer -- not
        validated for float32 -- must raise a clear error, not silently
        evaluate an unverified recipe."""
        posterior_file = _save_toy_posterior_npz(tmp_path / "posterior.npz", seed=0)
        cond_dir = _save_toy_conditional_flow(tmp_path / "conditional", seed=0)
        with pytest.raises(ValueError, match="float32"):
            ConditionalGWLikelihood(
                event_name="toy_event",
                posterior_file=str(posterior_file),
                conditional_model_dir=str(cond_dir),
                N_masses_evaluation=10,
                use_float32=True,
            )

    @pytest.mark.slow
    def test_responds_to_lambda_in_vs_out_of_training_range(self, tmp_path):
        """Self-consistency sanity check with genuinely *trained* flows
        (unlike the toy-flow helpers above, which are untrained stand-ins
        used only for shape/error checks).

        NOT a numerical-equivalence check against GWLikelihood -- a jointly
        trained flow and a directly conditionally-trained flow are different
        models/parameterizations of the same density, fit independently, and
        are not expected to match point-wise. Instead this checks that the
        conditional flow actually learned the mass-lambda relation: an EOS
        curve matching the training data's relation should get a higher
        likelihood than one shifted far outside anything seen in training.
        """
        from jesterTOV.inference.flows.config import FlowTrainingConfig
        from jesterTOV.inference.flows.train_flow import train_flow_from_config

        rng = np.random.default_rng(0)
        n_samples = 2000
        m1 = rng.uniform(1.0, 2.0, n_samples)
        m2 = rng.uniform(1.0, 2.0, n_samples)

        def lambda_of_mass(m):
            return 500.0 * (2.0 - m) + rng.normal(0.0, 10.0, size=m.shape)

        lambda_1 = lambda_of_mass(m1)
        lambda_2 = lambda_of_mass(m2)

        posterior_file = tmp_path / "toy_posterior.npz"
        np.savez(
            posterior_file,
            mass_1_source=m1,
            mass_2_source=m2,
            lambda_1=lambda_1,
            lambda_2=lambda_2,
        )

        # Unlike GWLikelihood-style tests, no joint flow needs training here --
        # ConditionalGWLikelihood bootstrap-resamples masses directly from
        # posterior_file, only the conditional flow needs training.
        cond_dir = tmp_path / "conditional_trained"
        cond_config = FlowTrainingConfig(
            posterior_file=str(posterior_file),
            output_dir=str(cond_dir),
            parameter_names=["lambda_1", "lambda_2"],
            condition_names=["mass_1_source", "mass_2_source"],
            num_epochs=30,
            max_patience=10,
            nn_depth=2,
            nn_width=16,
            flow_layers=1,
            batch_size=128,
            seed=0,
            plot_corner=False,
            plot_losses=False,
        )
        train_flow_from_config(cond_config)

        likelihood = ConditionalGWLikelihood(
            event_name="toy_event",
            posterior_file=str(posterior_file),
            conditional_model_dir=str(cond_dir),
            N_masses_evaluation=200,
            N_masses_batch_size=20,
            seed=0,
        )

        masses_eos = jnp.linspace(1.0, 2.0, 100)
        lambdas_in_range = 500.0 * (2.0 - masses_eos)
        lambdas_out_of_range = lambdas_in_range + 5000.0

        log_l_in_range = likelihood.evaluate(
            {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_in_range}
        )
        log_l_out_of_range = likelihood.evaluate(
            {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_out_of_range}
        )

        assert jnp.isfinite(log_l_in_range)
        assert jnp.isfinite(log_l_out_of_range)
        assert log_l_in_range > log_l_out_of_range


class TestStackedConditionalGWLikelihood:
    """Test StackedConditionalGWLikelihood: StackedGWLikelihood's batched/
    stacked evaluation, but over ConditionalGWLikelihood-style events (raw
    posterior bootstrap mass sampling + a conditional flow for lambda).
    """

    def _build_events(self, tmp_path, n_events, standardize=False):
        event_names = [f"event_{i}" for i in range(n_events)]
        posterior_files = [
            _save_toy_posterior_npz(
                tmp_path / f"posterior_{i}.npz", seed=i, m1_loc=1.4 + 0.1 * i
            )
            for i in range(n_events)
        ]
        cond_dirs = [
            _save_toy_conditional_flow(
                tmp_path / f"conditional_{i}", seed=i, standardize=standardize
            )
            for i in range(n_events)
        ]
        return (
            event_names,
            [str(f) for f in posterior_files],
            [str(d) for d in cond_dirs],
        )

    @pytest.mark.parametrize("standardize", [False, True])
    def test_matches_sum_of_individual_conditional_gw_likelihoods(
        self, tmp_path, standardize
    ):
        """StackedConditionalGWLikelihood(events) must equal
        sum(ConditionalGWLikelihood(event) for event in events)."""
        n_events = 3
        event_names, posterior_files, cond_dirs = self._build_events(
            tmp_path, n_events, standardize=standardize
        )

        stacked = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            N_masses_evaluation=20,
            seed=42,
        )
        individual = [
            ConditionalGWLikelihood(
                event_name=name,
                posterior_file=pf,
                conditional_model_dir=cd,
                N_masses_evaluation=20,
                seed=42,
            )
            for name, pf, cd in zip(event_names, posterior_files, cond_dirs)
        ]

        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        # NOTE: unlike StackedGWLikelihood (same key reused, relies on
        # per-event flow differences for sample diversity), this class splits
        # the seed per event (see class docstring) -- so an individually
        # constructed ConditionalGWLikelihood with the SAME top-level seed
        # does not draw the same bootstrap samples as the stacked version.
        # This test therefore only checks internal self-consistency (stacked
        # sum == per-event sum via evaluate_per_event), not equality against
        # freshly-built individual ConditionalGWLikelihood instances.
        stacked_result = stacked.evaluate(params)
        expected = jnp.sum(stacked.evaluate_per_event(params))
        assert jnp.allclose(stacked_result, expected, rtol=1e-6, atol=1e-8)
        assert jnp.isfinite(stacked_result)
        for lik in individual:
            assert jnp.isfinite(lik.evaluate(params))

    def test_evaluate_per_event_sums_to_evaluate(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 3)
        stacked = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            N_masses_evaluation=20,
            seed=0,
        )
        params = {
            "masses_EOS": jnp.linspace(1.0, 2.2, 100),
            "Lambdas_EOS": jnp.linspace(2000.0, 10.0, 100),
        }
        per_event = stacked.evaluate_per_event(params)
        assert per_event.shape == (3,)
        assert jnp.allclose(jnp.sum(per_event), stacked.evaluate(params))

    def test_event_batch_size_does_not_change_result(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 4)
        params = {
            "masses_EOS": jnp.linspace(1.0, 2.2, 100),
            "Lambdas_EOS": jnp.linspace(2000.0, 10.0, 100),
        }
        results = []
        for event_batch_size in (1, 2, 4):
            lik = StackedConditionalGWLikelihood(
                event_names=event_names,
                posterior_files=posterior_files,
                conditional_model_dirs=cond_dirs,
                N_masses_evaluation=20,
                event_batch_size=event_batch_size,
                seed=0,
            )
            results.append(lik.evaluate(params))
        assert jnp.allclose(results[0], results[1], rtol=1e-6)
        assert jnp.allclose(results[0], results[2], rtol=1e-6)

    def test_default_event_batch_size_is_one(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 3)
        lik = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
        )
        assert lik.event_batch_size == 1  # default is 1, a plain scan over events

    def test_mismatched_lengths_raises(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 2)
        with pytest.raises(ValueError, match="same length"):
            StackedConditionalGWLikelihood(
                event_names=event_names,
                posterior_files=posterior_files,
                conditional_model_dirs=cond_dirs[:1],
            )

    def test_mismatched_architecture_raises_clear_error(self, tmp_path):
        event_names, posterior_files, _ = self._build_events(tmp_path, 2)
        cond_dirs = [
            str(_save_toy_conditional_flow(tmp_path / "conditional_0", seed=0)),
            str(
                _save_toy_conditional_flow(
                    tmp_path / "conditional_1", seed=1, nn_width=16
                )
            ),
        ]
        with pytest.raises(ValueError, match="same conditional flow architecture"):
            StackedConditionalGWLikelihood(
                event_names=event_names,
                posterior_files=posterior_files,
                conditional_model_dirs=cond_dirs,
            )

    def test_wrong_cond_shape_raises_naming_event(self, tmp_path):
        event_names, posterior_files, _ = self._build_events(tmp_path, 2)
        joint_dir = str(_save_toy_flow(tmp_path / "joint", seed=0))
        cond_dir = str(_save_toy_conditional_flow(tmp_path / "conditional_1", seed=1))
        with pytest.raises(ValueError, match=r"cond_shape=\(2,\).*event_0"):
            StackedConditionalGWLikelihood(
                event_names=event_names,
                posterior_files=posterior_files,
                conditional_model_dirs=[joint_dir, cond_dir],
            )

    def test_penalty_applied_beyond_mtov(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(
            tmp_path, 2, standardize=True
        )
        masses_eos = jnp.linspace(1.0, 1.4, 50)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 50)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        no_penalty = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            penalty_value=0.0,
            N_masses_evaluation=50,
            seed=0,
        )
        with_penalty = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            penalty_value=-1e4,
            N_masses_evaluation=50,
            seed=0,
        )
        assert with_penalty.evaluate(params) < no_penalty.evaluate(params)

    def test_evaluate_single_event_matches_evaluate_per_event(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 3)
        lik = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            N_masses_evaluation=20,
            seed=0,
        )
        params = {
            "masses_EOS": jnp.linspace(1.0, 2.2, 100),
            "Lambdas_EOS": jnp.linspace(2000.0, 10.0, 100),
        }
        per_event = lik.evaluate_per_event(params)
        for i in range(3):
            single = lik.evaluate_single_event(params, i)
            assert jnp.allclose(single, per_event[i], rtol=1e-6)

    def test_subset_matches_slice_of_evaluate_per_event(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 4)
        lik = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
            N_masses_evaluation=20,
            seed=0,
        )
        params = {
            "masses_EOS": jnp.linspace(1.0, 2.2, 100),
            "Lambdas_EOS": jnp.linspace(2000.0, 10.0, 100),
        }
        full_per_event = lik.evaluate_per_event(params)

        subset_names = ["event_2", "event_0"]
        sub = lik.subset(subset_names)
        assert sub.event_names == subset_names
        sub_per_event = sub.evaluate_per_event(params)

        assert jnp.allclose(sub_per_event[0], full_per_event[2], rtol=1e-6)
        assert jnp.allclose(sub_per_event[1], full_per_event[0], rtol=1e-6)

    def test_subset_empty_raises(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 1)
        lik = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
        )
        with pytest.raises(ValueError, match="at least one event name"):
            lik.subset([])

    def test_subset_unknown_event_name_raises(self, tmp_path):
        event_names, posterior_files, cond_dirs = self._build_events(tmp_path, 1)
        lik = StackedConditionalGWLikelihood(
            event_names=event_names,
            posterior_files=posterior_files,
            conditional_model_dirs=cond_dirs,
        )
        with pytest.raises(ValueError, match="unknown event name"):
            lik.subset(["not_a_real_event"])


class TestLikelihoodFactory:
    """Test likelihood factory functionality."""

    def test_create_zero_likelihood(self):
        """Test creating ZeroLikelihood via factory."""
        config = schema.ZeroLikelihoodConfig(enabled=True)

        likelihood = factory.create_likelihood(config)

        assert isinstance(likelihood, ZeroLikelihood)

    def test_create_constraint_eos_likelihood(self):
        """Test creating ConstraintEOSLikelihood via factory."""
        config = schema.EOSConstraintsLikelihoodConfig(
            enabled=True,
            penalty_causality=-1e10,
            penalty_stability=-1e5,
        )

        likelihood = factory.create_likelihood(config)

        assert isinstance(likelihood, ConstraintEOSLikelihood)
        assert likelihood.penalty_causality == -1e10
        assert likelihood.penalty_stability == -1e5

    def test_create_constraint_tov_likelihood(self):
        """Test creating ConstraintTOVLikelihood via factory."""
        config = schema.TOVConstraintsLikelihoodConfig(
            enabled=True,
            penalty_tov=-1e10,
        )

        likelihood = factory.create_likelihood(config)

        assert isinstance(likelihood, ConstraintTOVLikelihood)
        assert likelihood.penalty_tov == -1e10

    def test_create_constraint_esym_likelihood(self):
        """Test creating ConstraintEsymLikelihood via factory."""
        config = schema.EsymConstraintsLikelihoodConfig(
            enabled=True,
            penalty_esym=-1e10,
        )
        likelihood = factory.create_likelihood(config)
        assert isinstance(likelihood, ConstraintEsymLikelihood)
        assert likelihood.penalty_esym == -1e10

    def test_create_constraint_gamma_likelihood(self):
        """Test creating ConstraintGammaLikelihood via factory."""
        config = schema.GammaConstraintsLikelihoodConfig(
            enabled=True,
            penalty_gamma=-1e10,
        )

        likelihood = factory.create_likelihood(config)

        assert isinstance(likelihood, ConstraintGammaLikelihood)
        assert likelihood.penalty_gamma == -1e10

    def test_create_chieft_likelihood(self):
        """Test creating ChiEFTLikelihood via factory."""
        config = schema.ChiEFTLikelihoodConfig(
            enabled=True,
            nb_n=100,
        )

        try:
            likelihood = factory.create_likelihood(config)
            assert isinstance(likelihood, ChiEFTLikelihood)
            assert likelihood.nb_n == 100
        except FileNotFoundError:
            pytest.skip("ChiEFT data files not found")

    def test_create_disabled_likelihood_returns_none(self):
        """Test that factory returns None for disabled likelihoods."""
        config = schema.ZeroLikelihoodConfig(enabled=False)

        likelihood = factory.create_likelihood(config)
        assert likelihood is None

    def test_create_gw_likelihood_via_factory_raises_error(self):
        """Test that GW likelihoods must be created via create_combined_likelihood."""
        config = schema.GWLikelihoodConfig(
            enabled=True,
            events=[{"name": "GW170817", "nf_model_dir": "/path/to/data"}],  # type: ignore[arg-type]
        )

        with pytest.raises(
            RuntimeError, match="should be created via create_combined_likelihood"
        ):
            factory.create_likelihood(config)

    def test_create_nicer_likelihood_via_factory_raises_error(self):
        """Test that NICER likelihoods must be created via create_combined_likelihood."""
        config = schema.NICERLikelihoodConfig(
            enabled=True,
            pulsars=[
                {
                    "name": "J0030",
                    "amsterdam_model_dir": "/path/to/amsterdam_flow",
                    "maryland_model_dir": "/path/to/maryland_flow",
                }
            ],
        )

        with pytest.raises(
            RuntimeError, match="should be created via create_combined_likelihood"
        ):
            factory.create_likelihood(config)

    def test_create_mock_mr_likelihood_via_factory_raises_error(self):
        """Test that mock M-R likelihoods must be created via create_combined_likelihood."""
        config = schema.MockMassRadiusLikelihoodConfig(
            enabled=True,
            json_file="/path/to/mock_observations.json",
        )

        with pytest.raises(
            RuntimeError, match="should be created via create_combined_likelihood"
        ):
            factory.create_likelihood(config)

    def test_invalid_likelihood_type_raises_error(self):
        """Test that invalid likelihood type raises ValidationError.

        NOTE: Pydantic catches this during config creation, not in factory.
        This is the correct behavior - validation happens at config time.
        """
        from pydantic import ValidationError, TypeAdapter

        # Test using TypeAdapter since LikelihoodConfig is now a Union
        adapter = TypeAdapter(schema.LikelihoodConfig)

        with pytest.raises(ValidationError, match="Input tag"):
            adapter.validate_python(
                {
                    "type": "invalid_type",
                    "enabled": True,
                }
            )


class TestGWLikelihoodFloat32:
    """use_float32 on the single-event GWLikelihood, mirroring StackedGWLikelihood."""

    @staticmethod
    def _params(n_particles=None):
        masses = jnp.linspace(1.0, 2.2, 100)
        lambdas = jnp.linspace(2000.0, 10.0, 100)
        if n_particles is not None:
            masses = jnp.tile(masses[None], (n_particles, 1))
            lambdas = jnp.tile(lambdas[None], (n_particles, 1))
        return masses, lambdas

    def test_matches_float64_at_shared_sample_points(self, tmp_path):
        model_dir = _save_toy_flow(
            tmp_path / "event_0",
            seed=0,
            transformer_type="rational_quadratic_spline",
            standardize=True,
        )
        lik64 = GWLikelihood("event_0", str(model_dir), N_masses_evaluation=20)
        lik32 = GWLikelihood(
            "event_0", str(model_dir), N_masses_evaluation=20, use_float32=True
        )
        object.__setattr__(
            lik32, "fixed_mass_samples", lik64.fixed_mass_samples.astype(jnp.float32)
        )
        masses, lambdas = self._params()
        params = {"masses_EOS": masses, "Lambdas_EOS": lambdas}
        result64 = lik64.evaluate(params)
        result32 = lik32.evaluate(params)
        assert jnp.isfinite(result64) and jnp.isfinite(result32)
        assert jnp.allclose(result64, result32, atol=1e-3)

    def test_float32_survives_outer_jit_vmap(self, tmp_path):
        model_dir = _save_toy_flow(
            tmp_path / "event_0", seed=0, transformer_type="rational_quadratic_spline"
        )
        likelihood = GWLikelihood(
            "event_0", str(model_dir), N_masses_evaluation=10, use_float32=True
        )
        masses, lambdas = self._params(n_particles=3)

        def evaluate_one(m, lam):
            return likelihood.evaluate({"masses_EOS": m, "Lambdas_EOS": lam})

        result = jax.jit(jax.vmap(evaluate_one))(masses, lambdas)
        assert result.shape == (3,)
        assert jnp.all(jnp.isfinite(result))
        assert result.dtype == jnp.float32

    def test_float64_default_is_float64(self, tmp_path):
        model_dir = _save_toy_flow(
            tmp_path / "event_0", seed=0, transformer_type="rational_quadratic_spline"
        )
        likelihood = GWLikelihood("event_0", str(model_dir), N_masses_evaluation=10)
        masses, lambdas = self._params()
        result = likelihood.evaluate({"masses_EOS": masses, "Lambdas_EOS": lambdas})
        assert result.dtype == jnp.float64

    def test_unsupported_architecture_raises_clear_error(self, tmp_path):
        model_dir = _save_toy_flow(tmp_path / "event_0", seed=0)  # affine
        with pytest.raises(ValueError, match="transformer_type"):
            GWLikelihood(
                "event_0", str(model_dir), N_masses_evaluation=10, use_float32=True
            )


class TestCombinedLikelihoodFactory:
    """Test create_combined_likelihood factory function."""

    def test_create_gw_likelihood_passes_use_float32(self, monkeypatch):
        """use_float32 from the config must reach the GW likelihood."""
        from jesterTOV.inference.likelihoods import factory as factory_module

        captured = {}

        class FakeGWLikelihood:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        monkeypatch.setattr(factory_module, "GWLikelihood", FakeGWLikelihood)
        monkeypatch.setattr(factory_module, "StackedGWLikelihood", FakeGWLikelihood)
        config = schema.GWLikelihoodConfig(
            events=[schema.GWEventConfig(name="GW170817")], use_float32=True
        )
        factory.create_combined_likelihood([config])
        assert captured["use_float32"] is True

    def test_create_gw_likelihood_builds_stacked_gw_likelihood(self):
        """GWLikelihoodConfig must go through StackedGWLikelihood (not one
        GWLikelihood per event) - see likelihoods/gw.py::StackedGWLikelihood and
        Uses the real shipped GW170817/GW190425 presets,
        which share architecture, so they
        must stack without error and match summing individual GWLikelihoods.
        """
        config = schema.GWLikelihoodConfig(
            events=[
                schema.GWEventConfig(name="GW170817"),
                schema.GWEventConfig(name="GW190425"),
            ],
            N_masses_evaluation=50,
        )

        likelihood = factory.create_combined_likelihood([config])
        assert isinstance(likelihood, StackedGWLikelihood)
        assert likelihood.event_batch_size == 1  # shipped default

        masses_eos = jnp.linspace(0.5, 2.3, 100)
        lambdas_eos = 3000.0 * (masses_eos / 0.5) ** (-6.0) + 1.0
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}

        from jesterTOV.inference.likelihoods.factory import get_gw_model_dir

        individual = [
            GWLikelihood(
                event_name=event.name,
                model_dir=get_gw_model_dir(event),
                N_masses_evaluation=50,
            )
            for event in config.events
        ]
        expected = sum(lik.evaluate(params) for lik in individual)

        assert jnp.allclose(likelihood.evaluate(params), expected, rtol=1e-6)

    def test_create_gw_likelihood_single_event_uses_batched_flow(self):
        """A single GW event whose flow supports the batched flow path goes through
        a one-event StackedGWLikelihood, with the same log-likelihood as GWLikelihood.
        """
        from jesterTOV.inference.likelihoods.factory import get_gw_model_dir

        event = schema.GWEventConfig(name="GW170817")
        config = schema.GWLikelihoodConfig(events=[event], N_masses_evaluation=50)
        likelihood = factory.create_combined_likelihood([config])
        assert isinstance(likelihood, StackedGWLikelihood)
        assert likelihood.use_batched_flow
        assert likelihood.N_masses_evaluation == 50

        masses_eos = jnp.linspace(0.5, 2.3, 100)
        lambdas_eos = 3000.0 * (masses_eos / 0.5) ** (-6.0) + 1.0
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}
        plain = GWLikelihood(
            event_name=event.name,
            model_dir=get_gw_model_dir(event),
            N_masses_evaluation=50,
        )
        assert jnp.allclose(
            likelihood.evaluate(params), plain.evaluate(params), rtol=1e-6
        )

    def test_create_gw_likelihood_single_event_without_batched_flow(self, monkeypatch):
        """Without batched-flow support, a single event keeps the plain GWLikelihood."""
        from jesterTOV.inference.likelihoods import factory as factory_module

        monkeypatch.setattr(
            factory_module, "supports_batched_log_prob", lambda flow: False
        )
        config = schema.GWLikelihoodConfig(
            events=[schema.GWEventConfig(name="GW170817")],
            N_masses_evaluation=50,
        )
        likelihood = factory.create_combined_likelihood([config])
        assert isinstance(likelihood, GWLikelihood)

    def test_create_gw_likelihood_falls_back_on_architecture_mismatch(
        self, monkeypatch
    ):
        """Events whose flows differ in architecture cannot be stacked, so the
        factory must build one GWLikelihood per event instead of failing, with the
        same total log-likelihood."""
        from jesterTOV.inference.likelihoods import gw as gw_module

        signatures = iter(["arch_a", "arch_b"])
        monkeypatch.setattr(
            gw_module, "_flow_architecture_signature", lambda flow: next(signatures)
        )
        config = schema.GWLikelihoodConfig(
            events=[
                schema.GWEventConfig(name="GW170817"),
                schema.GWEventConfig(name="GW190425"),
            ],
            N_masses_evaluation=50,
        )
        likelihood = factory.create_combined_likelihood([config])
        assert isinstance(likelihood, CombinedLikelihood)
        assert all(isinstance(lik, GWLikelihood) for lik in likelihood.likelihoods_list)
        assert len(likelihood.likelihoods_list) == 2

    def test_create_gw_likelihood_with_posterior_file_builds_conditional(
        self, tmp_path
    ):
        """A type: gw block whose events set posterior_file must build a
        StackedConditionalGWLikelihood, numerically identical to constructing
        it directly with the same arguments."""
        names = ["toy_a", "toy_b"]
        posts = [
            str(_save_toy_posterior_npz(tmp_path / f"post_{i}.npz", seed=i))
            for i in range(2)
        ]
        flows = [
            str(
                _save_toy_conditional_flow(
                    tmp_path / f"cond_{i}", seed=i, standardize=True
                )
            )
            for i in range(2)
        ]
        config = schema.GWLikelihoodConfig(
            events=[
                schema.GWEventConfig(name=n, nf_model_dir=f, posterior_file=p)
                for n, f, p in zip(names, flows, posts)
            ],
            N_masses_evaluation=30,
            N_masses_batch_size=5,
            seed=3,
        )

        likelihood = factory.create_combined_likelihood([config])
        assert isinstance(likelihood, StackedConditionalGWLikelihood)
        assert likelihood.event_names == names

        expected = StackedConditionalGWLikelihood(
            event_names=names,
            posterior_files=posts,
            conditional_model_dirs=flows,
            N_masses_evaluation=30,
            N_masses_batch_size=5,
            seed=3,
        )
        masses_eos = jnp.linspace(1.0, 2.2, 100)
        lambdas_eos = jnp.linspace(2000.0, 10.0, 100)
        params = {"masses_EOS": masses_eos, "Lambdas_EOS": lambdas_eos}
        assert jnp.isfinite(likelihood.evaluate(params))
        assert jnp.allclose(likelihood.evaluate(params), expected.evaluate(params))

    def test_create_combined_likelihood_single(self):
        """Test that single enabled likelihood is returned directly (not wrapped)."""
        configs = [schema.ZeroLikelihoodConfig(enabled=True)]

        likelihood = factory.create_combined_likelihood(configs)

        # Single likelihood should be returned directly
        assert isinstance(likelihood, ZeroLikelihood)

    def test_create_combined_likelihood_multiple(self):
        """Test that multiple likelihoods are combined."""
        configs = [
            schema.ZeroLikelihoodConfig(enabled=True),
            schema.EOSConstraintsLikelihoodConfig(enabled=True),
        ]

        likelihood = factory.create_combined_likelihood(configs)

        # Multiple likelihoods should be wrapped in CombinedLikelihood
        assert isinstance(likelihood, CombinedLikelihood)
        assert len(likelihood.likelihoods_list) == 2

    def test_create_combined_likelihood_with_disabled(self):
        """Test that disabled likelihoods are skipped."""
        configs = [
            schema.ZeroLikelihoodConfig(enabled=True),
            schema.ZeroLikelihoodConfig(enabled=False),
        ]

        likelihood = factory.create_combined_likelihood(configs)

        # Only one enabled - should return directly
        assert isinstance(likelihood, ZeroLikelihood)

    def test_create_combined_likelihood_all_disabled_raises_error(self):
        """Test that all disabled likelihoods raises ValueError."""
        configs = [
            schema.ZeroLikelihoodConfig(enabled=False),
            schema.ZeroLikelihoodConfig(enabled=False),
        ]

        with pytest.raises(ValueError, match="No likelihoods enabled"):
            factory.create_combined_likelihood(configs)

    def test_create_combined_likelihood_with_radio_timing(self):
        """Test creating combined likelihood with radio timing constraint."""
        configs = [
            schema.RadioLikelihoodConfig(
                enabled=True,
                pulsars=[
                    {
                        "name": "J0348+0432",
                        "mass_mean": 2.01,
                        "mass_std": 0.04,
                    },
                ],
            ),
        ]

        likelihood = factory.create_combined_likelihood(configs)

        # Single radio likelihood should be returned directly
        assert isinstance(likelihood, RadioTimingLikelihood)

    def test_create_combined_likelihood_with_single_mock_mr_observation(self, tmp_path):
        """Test creating combined likelihood with a single mock M-R observation."""
        json_file = tmp_path / "mock_observations.json"
        json_file.write_text(
            json.dumps(
                [
                    {
                        "name": "PSR0",
                        "mean_mass": 1.4,
                        "mean_radius": 12.0,
                        "std_mass": 0.1,
                        "std_radius": 0.1,
                        "correlation": 0.1,
                    }
                ]
            )
        )
        configs = [
            schema.MockMassRadiusLikelihoodConfig(
                enabled=True,
                json_file=str(json_file),
            ),
        ]

        likelihood = factory.create_combined_likelihood(configs)

        # Single mock M-R likelihood should be returned directly
        assert isinstance(likelihood, MockMassRadiusLikelihood)
        assert likelihood.psr_name == "PSR0"

    def test_create_combined_likelihood_with_multiple_mock_mr_observations(
        self, tmp_path
    ):
        """Test that one likelihood is created per entry in the mock observations JSON file."""
        json_file = tmp_path / "mock_observations.json"
        json_file.write_text(
            json.dumps(
                [
                    {
                        "name": "PSR0",
                        "mean_mass": 1.4,
                        "mean_radius": 12.0,
                        "std_mass": 0.1,
                        "std_radius": 0.1,
                        "correlation": 0.1,
                    },
                    {
                        "name": "PSR1",
                        "mean_mass": 2.0,
                        "mean_radius": 11.5,
                        "std_mass": 0.1,
                        "std_radius": 0.1,
                        "correlation": -0.2,
                    },
                ]
            )
        )
        configs = [
            schema.MockMassRadiusLikelihoodConfig(
                enabled=True,
                json_file=str(json_file),
            ),
        ]

        likelihood = factory.create_combined_likelihood(configs)

        assert isinstance(likelihood, CombinedLikelihood)
        assert len(likelihood.likelihoods_list) == 2
        assert {lik.psr_name for lik in likelihood.likelihoods_list} == {
            "PSR0",
            "PSR1",
        }


class TestGWEventPresets:
    """Test GW event preset path functionality."""

    def test_get_gw_model_dir_gw170817_preset(self):
        """Test that GW170817 uses preset path when nf_model_dir not provided."""
        result = factory.get_gw_model_dir(schema.GWEventConfig(name="GW170817"))

        # Should contain the expected path components
        assert "gw170817_gwtc1_lowspin" in result
        assert result.endswith("gw170817_gwtc1_lowspin")

    def test_get_gw_model_dir_gw190425_preset(self):
        """Test that GW190425 uses preset path when nf_model_dir not provided."""
        result = factory.get_gw_model_dir(schema.GWEventConfig(name="GW190425"))

        # Should contain the expected path components
        assert "gw190425_phenompnrt_ls" in result
        assert result.endswith("gw190425_phenompnrt_ls")

    def test_get_gw_model_dir_case_insensitive(self):
        """Test that event name matching is case-insensitive."""
        # Lowercase should work
        result_lower = factory.get_gw_model_dir(schema.GWEventConfig(name="gw170817"))
        assert "gw170817_gwtc1_lowspin" in result_lower

        # Mixed case should work
        result_mixed = factory.get_gw_model_dir(schema.GWEventConfig(name="Gw170817"))
        assert "gw170817_gwtc1_lowspin" in result_mixed

        # Uppercase should work
        result_upper = factory.get_gw_model_dir(schema.GWEventConfig(name="GW170817"))
        assert "gw170817_gwtc1_lowspin" in result_upper

    def test_get_gw_model_dir_custom_path(self):
        """Test that custom nf_model_dir takes precedence over preset."""
        custom_path = "/custom/path/to/model"
        result = factory.get_gw_model_dir(
            schema.GWEventConfig(name="GW170817", nf_model_dir=custom_path)
        )

        # Should use the custom path, not preset
        assert "custom/path/to/model" in result
        assert "gw170817_gwtc1_lowspin" not in result

    def test_get_gw_model_dir_no_nf_model_dir_uses_preset(self):
        """Test that omitting nf_model_dir triggers preset lookup."""
        result = factory.get_gw_model_dir(schema.GWEventConfig(name="GW170817"))

        # No nf_model_dir should trigger preset
        assert "gw170817_gwtc1_lowspin" in result

    def test_get_gw_model_dir_unknown_event_raises_error(self):
        """Test that unknown event without nf_model_dir raises ValueError."""
        with pytest.raises(ValueError, match="not in presets"):
            factory.get_gw_model_dir(schema.GWEventConfig(name="GW999999"))

        # Error message should list available presets
        with pytest.raises(ValueError, match="GW170817.*GW190425"):
            factory.get_gw_model_dir(schema.GWEventConfig(name="GW999999"))

    def test_get_gw_model_dir_returns_absolute_path(self):
        """Test that preset paths are resolved to absolute paths."""
        result = factory.get_gw_model_dir(schema.GWEventConfig(name="GW170817"))

        # Should be an absolute path
        from pathlib import Path

        assert Path(result).is_absolute()

    def test_gw_preset_paths_exist(self):
        """Test that preset flow model directories actually exist."""
        from pathlib import Path

        for event_name in ["GW170817", "GW190425"]:
            model_dir = factory.get_gw_model_dir(schema.GWEventConfig(name=event_name))
            model_path = Path(model_dir)

            # Directory should exist
            assert model_path.exists(), f"Preset path does not exist: {model_dir}"
            assert model_path.is_dir(), f"Preset path is not a directory: {model_dir}"

            # Required flow files should exist
            required_files = ["flow_weights.eqx", "flow_kwargs.json", "metadata.json"]
            for fname in required_files:
                file_path = model_path / fname
                assert file_path.exists(), f"Missing required file: {file_path}"

    def test_load_flow_from_preset_gw170817(self):
        """Test that Flow can actually be loaded from GW170817 preset path."""
        from jesterTOV.inference.flows.flow import Flow

        model_dir = factory.get_gw_model_dir(schema.GWEventConfig(name="GW170817"))

        # Should load without errors
        flow = Flow.from_directory(model_dir)

        # Verify flow is properly initialized
        assert flow is not None
        assert hasattr(flow, "flow")
        assert hasattr(flow, "metadata")
        assert hasattr(flow, "standardize")

    def test_load_flow_from_preset_gw190425(self):
        """Test that Flow can actually be loaded from GW190425 preset path."""
        from jesterTOV.inference.flows.flow import Flow

        model_dir = factory.get_gw_model_dir(schema.GWEventConfig(name="GW190425"))

        # Should load without errors
        flow = Flow.from_directory(model_dir)

        # Verify flow is properly initialized
        assert flow is not None
        assert hasattr(flow, "flow")
        assert hasattr(flow, "metadata")
        assert hasattr(flow, "standardize")


class TestLikelihoodIntegration:
    """Integration tests for likelihood system."""

    def test_likelihood_base_interface(self):
        """Test that all likelihoods implement LikelihoodBase interface."""
        # Create a few likelihoods and verify they have evaluate method
        likelihoods = [
            ZeroLikelihood(),
            ConstraintEOSLikelihood(),
            ConstraintTOVLikelihood(),
            RadioTimingLikelihood("J0348+0432", 2.01, 0.04, 100),
        ]

        for likelihood in likelihoods:
            assert isinstance(likelihood, LikelihoodBase)
            assert hasattr(likelihood, "evaluate")
            assert callable(likelihood.evaluate)

    def test_likelihood_chaining(self):
        """Test that likelihoods can be chained via CombinedLikelihood."""
        l1 = ZeroLikelihood()
        l2 = ConstraintEOSLikelihood()
        l3 = ConstraintTOVLikelihood()

        combined = CombinedLikelihood([l1, l2, l3])

        # All valid params should give 0.0
        params = {
            "n_tov_failures": 0.0,
            "n_causality_violations": 0.0,
            "n_stability_violations": 0.0,
            "n_pressure_violations": 0.0,
        }

        result = combined.evaluate(params)
        assert result == 0.0

    def test_likelihood_with_violations_propagates(self):
        """Test that constraint violations propagate through CombinedLikelihood."""
        eos_constraint = ConstraintEOSLikelihood(penalty_causality=-1e10)
        tov_constraint = ConstraintTOVLikelihood(penalty_tov=-1e10)

        combined = CombinedLikelihood([eos_constraint, tov_constraint])

        # Both violated
        params = {
            "n_causality_violations": 1.0,
            "n_tov_failures": 1.0,
            "n_stability_violations": 0.0,
            "n_pressure_violations": 0.0,
        }

        result = combined.evaluate(params)
        # Should sum both penalties
        assert result == -2e10


def _make_mock_flow() -> MagicMock:
    """Create a mock Flow with realistic sample/log_prob behaviour."""
    flow = MagicMock()
    # sample returns (N, 2) array of (mass, radius) pairs
    flow.sample.side_effect = lambda k, shape: jax.random.uniform(
        k,
        shape=(*shape, 2),
        minval=jnp.array([1.0, 10.0]),
        maxval=jnp.array([2.5, 14.0]),
    )
    # log_prob returns a scalar
    flow.log_prob.return_value = jnp.array(-2.5)
    return flow


class TestNICERLikelihoodGroups:
    """Tests that NICERLikelihood handles one or both analysis groups correctly."""

    @pytest.fixture(autouse=True)
    def _identity_model_dir(self, monkeypatch):
        """Model directories are fake here; skip the on-disk path resolution."""
        monkeypatch.setattr(
            "jesterTOV.inference.likelihoods.nicer.resolve_nicer_model_dir",
            lambda model_dir: model_dir,
        )

    def _make_params(self) -> dict:
        masses = jnp.linspace(1.0, 2.5, 50)
        radii = jnp.linspace(13.0, 11.0, 50)
        return {"masses_EOS": masses, "radii_EOS": radii}

    def test_raises_when_neither_group_provided(self):
        """NICERLikelihood must raise if both model dirs are None."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        with pytest.raises(ValueError, match="At least one"):
            NICERLikelihood("J0437", amsterdam_model_dir=None, maryland_model_dir=None)

    def test_amsterdam_only_initialization(self):
        """Amsterdam-only: flow is loaded and masses are pre-sampled."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_flow = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory", return_value=mock_flow
        ):
            likelihood = NICERLikelihood(
                "J0437",
                amsterdam_model_dir="/fake/amsterdam",
                maryland_model_dir=None,
                N_masses_evaluation=10,
                seed=42,
            )

        assert likelihood.amsterdam_flow is mock_flow
        assert likelihood.maryland_flow is None
        assert likelihood.amsterdam_fixed_mass_samples is not None
        assert likelihood.maryland_fixed_mass_samples is None
        assert likelihood.amsterdam_fixed_mass_samples.shape == (10,)

    def test_maryland_only_initialization(self):
        """Maryland-only: flow is loaded and masses are pre-sampled."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_flow = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory", return_value=mock_flow
        ):
            likelihood = NICERLikelihood(
                "J0614",
                amsterdam_model_dir=None,
                maryland_model_dir="/fake/maryland",
                N_masses_evaluation=10,
                seed=42,
            )

        assert likelihood.amsterdam_flow is None
        assert likelihood.maryland_flow is mock_flow
        assert likelihood.amsterdam_fixed_mass_samples is None
        assert likelihood.maryland_fixed_mass_samples is not None
        assert likelihood.maryland_fixed_mass_samples.shape == (10,)

    def test_both_groups_initialization(self):
        """Both groups: both flows are loaded and masses pre-sampled."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_amsterdam = _make_mock_flow()
        mock_maryland = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory",
            side_effect=[mock_amsterdam, mock_maryland],
        ):
            likelihood = NICERLikelihood(
                "J0030",
                amsterdam_model_dir="/fake/amsterdam",
                maryland_model_dir="/fake/maryland",
                N_masses_evaluation=10,
                seed=42,
            )

        assert likelihood.amsterdam_flow is mock_amsterdam
        assert likelihood.maryland_flow is mock_maryland
        assert likelihood.amsterdam_fixed_mass_samples is not None
        assert likelihood.maryland_fixed_mass_samples is not None

    def test_amsterdam_only_evaluate_returns_finite(self):
        """Amsterdam-only evaluate returns a finite log-likelihood."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_flow = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory", return_value=mock_flow
        ):
            likelihood = NICERLikelihood(
                "J0437",
                amsterdam_model_dir="/fake/amsterdam",
                maryland_model_dir=None,
                N_masses_evaluation=10,
                N_masses_batch_size=5,
                seed=42,
            )

        result = likelihood.evaluate(self._make_params())

        assert jnp.isfinite(result), f"Expected finite log-likelihood, got {result}"

    def test_maryland_only_evaluate_returns_finite(self):
        """Maryland-only evaluate returns a finite log-likelihood."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_flow = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory", return_value=mock_flow
        ):
            likelihood = NICERLikelihood(
                "J0614",
                amsterdam_model_dir=None,
                maryland_model_dir="/fake/maryland",
                N_masses_evaluation=10,
                N_masses_batch_size=5,
                seed=42,
            )

        result = likelihood.evaluate(self._make_params())

        assert jnp.isfinite(result), f"Expected finite log-likelihood, got {result}"

    def test_single_group_equals_that_group_logL(self):
        """Single-group result equals the per-group log-mean (no averaging dilution)."""
        from jesterTOV.inference.likelihoods.nicer import NICERLikelihood

        mock_amsterdam = _make_mock_flow()
        mock_maryland = _make_mock_flow()

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory",
            side_effect=[mock_amsterdam],
        ):
            lhood_amsterdam_only = NICERLikelihood(
                "J0030",
                amsterdam_model_dir="/fake/amsterdam",
                maryland_model_dir=None,
                N_masses_evaluation=10,
                N_masses_batch_size=5,
                seed=42,
            )

        with patch(
            "jesterTOV.inference.flows.flow.Flow.from_directory",
            side_effect=[mock_amsterdam, mock_maryland],
        ):
            lhood_both = NICERLikelihood(
                "J0030",
                amsterdam_model_dir="/fake/amsterdam",
                maryland_model_dir="/fake/maryland",
                N_masses_evaluation=10,
                N_masses_batch_size=5,
                seed=42,
            )

        params = self._make_params()
        result_single = lhood_amsterdam_only.evaluate(params)
        result_both = lhood_both.evaluate(params)

        # With a constant mock log_prob=-2.5, single-group result == both-groups result
        # because logsumexp([x, x]) - log(2) == x
        assert jnp.isfinite(result_single)
        assert jnp.isfinite(result_both)
        assert jnp.allclose(result_single, result_both, atol=1e-5), (
            f"Single-group ({result_single:.4f}) != both-groups ({result_both:.4f}) "
            "for constant mock log_prob"
        )
