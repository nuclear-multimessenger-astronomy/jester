"""SMC with Gaussian Random Walk Metropolis-Hastings kernel."""

from typing import Callable, NamedTuple, cast

import jax
import jax.numpy as jnp
from jax import flatten_util
from jaxtyping import Array

from jesterTOV.inference.base import (
    LikelihoodBase,
    Prior,
    BijectiveTransform,
    NtoMTransform,
)
from jesterTOV.inference.config.schema import SMCRandomWalkSamplerConfig
from jesterTOV.inference.samplers.blackjax.smc.base import BlackjaxSMCSampler
from jesterTOV.logging_config import get_logger

from blackjax.mcmc import random_walk
from blackjax.mcmc.random_walk import RWState
from blackjax.smc import extend_params
from blackjax.smc.tuning.from_kernel_info import update_scale_from_acceptance_rate
from blackjax.smc.tuning.from_particles import particles_covariance_matrix

from jesterTOV.inference.samplers.blackjax.smc.independence import (
    BoxLogit,
    fit_proposal,
    sample_student_t,
    student_t_log_density,
)

logger = get_logger("jester")


class MixedMoveInfo(NamedTuple):
    """Information of one move of the mixed random-walk / independence kernel."""

    acceptance_rate: Array
    is_accepted: Array
    refreshed: Array  # an independence move was accepted: the particle is a fresh draw


class BlackJAXSMCRandomWalkSampler(BlackjaxSMCSampler):
    """SMC with Gaussian Random Walk Metropolis-Hastings kernel.

    This sampler uses a simple random walk proposal with adaptive sigma tuning.
    Recommended for most use cases due to simplicity and robustness.

    The proposal covariance is adapted from current particles at each tempering
    step and scaled by a fixed sigma^2 parameter.

    Parameters
    ----------
    likelihood : LikelihoodBase
        Likelihood object
    prior : Prior
        Prior object
    sample_transforms : list[BijectiveTransform]
        Sample transforms (typically empty for SMC)
    likelihood_transforms : list[NtoMTransform]
        Likelihood transforms
    config : SMCRandomWalkSamplerConfig
        Random walk SMC configuration
    seed : int, optional
        Random seed (default: 0)
    """

    def __init__(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sample_transforms: list[BijectiveTransform],
        likelihood_transforms: list[NtoMTransform],
        config: SMCRandomWalkSamplerConfig,
        seed: int = 0,
    ) -> None:
        """Initialize Random Walk SMC sampler."""
        super().__init__(
            likelihood, prior, sample_transforms, likelihood_transforms, config, seed
        )

    def _get_kernel_name(self) -> str:
        """Return kernel name."""
        return "random_walk"

    def _setup_mcmc_kernel(
        self,
        logprior_fn: Callable,
        loglikelihood_fn: Callable,
        logposterior_fn: Callable,
        initial_particles: Array,
    ) -> tuple[Callable, Callable, dict, Callable]:
        """Setup Random Walk kernel with covariance adaptation.

        The proposal covariance is computed from current particles and scaled by a
        fixed sigma^2 factor. Only the covariance shape is adapted, not the overall scale.

        Parameters
        ----------
        logprior_fn : Callable
            Log prior function (not used for random walk)
        loglikelihood_fn : Callable
            Log likelihood function (not used for random walk)
        logposterior_fn : Callable
            Log posterior function (not used for random walk)
        initial_particles : Array
            Initial particle positions for computing initial covariance

        Returns
        -------
        tuple[Callable, Callable, dict, Callable]
            (mcmc_step_fn, mcmc_init_fn, init_params, mcmc_parameter_update_fn)
        """
        # Type narrow config for this subclass
        config = cast(SMCRandomWalkSamplerConfig, self.config)

        logger.info("Using random walk kernel")
        logger.info(f"Fixed sigma scaling: {config.random_walk_sigma}")

        # Setup random walk kernel with additive step
        kernel = random_walk.build_additive_step()

        # Compute initial covariance from initial particles
        init_cov = particles_covariance_matrix(initial_particles)
        # Ensure 2D array (n_dim, n_dim) even for 1D problems
        init_cov = jnp.atleast_2d(init_cov)
        # Scale by fixed sigma^2
        init_cov = init_cov * (config.random_walk_sigma**2)

        n_particles = initial_particles.shape[0]

        # Wrap kernel to match expected signature. `scale` is an extra per-particle
        # multiplicative correction on top of the sigma-scaled empirical covariance; it stays
        # at 1.0 (a no-op) unless adaptive_step_size is enabled.
        def mcmc_step_fn(rng_key, state, logdensity_fn, **params):
            """Random walk step function with multivariate normal proposal."""
            cov = params.get("cov", init_cov)
            scale = params.get("scale", 1.0)
            proposal_cov = (scale**2) * cov

            def proposal_distribution(key, position):
                """Multivariate normal proposal using covariance matrix."""
                x, ravel_fn = flatten_util.ravel_pytree(position)
                return ravel_fn(
                    jax.random.multivariate_normal(key, jnp.zeros_like(x), proposal_cov)
                )

            return kernel(rng_key, state, logdensity_fn, proposal_distribution)

        # With cached log L (see BlackjaxSMCSampler.sample), each particle is [parameters, log L].
        # The proposal moves the parameters only, evaluates the true likelihood once at the new
        # point and stores it in the last slot; blackjax's RMH kernel then evaluates the tempered
        # density, prior + lambda * cached log L, and accepts or rejects as usual. The likelihood is
        # thus evaluated once per move and nowhere else in the SMC step.
        cache = self._cache_loglikelihood
        n_dim = initial_particles.shape[1]
        rmh_kernel = random_walk.build_rmh()

        def cached_mcmc_step_fn(rng_key, state, logdensity_fn, **params):
            cov = params.get("cov", init_cov)
            scale = params.get("scale", 1.0)
            proposal_cov = (scale**2) * cov

            def propose(key, position):
                x = position[:n_dim]
                x_new = x + jax.random.multivariate_normal(
                    key, jnp.zeros_like(x), proposal_cov
                )
                return jnp.append(x_new, loglikelihood_fn(x_new))

            return rmh_kernel(rng_key, state, logdensity_fn, propose)

        smc_step_fn = cached_mcmc_step_fn if cache else mcmc_step_fn

        def parameters_of(particles: Array) -> Array:
            return particles[:, :n_dim] if cache else particles

        p_ind = config.independence_probability
        if p_ind > 0:
            smc_step_fn, add_independence_params = self._mixed_kernel(
                loglikelihood_fn, initial_particles, init_cov, cache, n_dim, config
            )
        else:

            def add_independence_params(params: dict, particles: Array) -> dict:
                return params

        # Init function for random walk
        mcmc_init_fn = random_walk.init

        if not config.adaptive_step_size:
            init_params = add_independence_params(
                extend_params({"cov": init_cov}),  # type: ignore[arg-type]
                initial_particles,
            )

            # Define parameter update function with covariance adaptation only
            def fixed_sigma_update_fn(key, previous_params, state, info):
                """Adapt proposal covariance based on current particle distribution.

                The covariance matrix is computed from current particles and scaled by
                the fixed sigma^2 parameter. No scale adaptation is performed.
                """
                # Note: state here is TemperedSMCState, particles are at state.particles
                cov = particles_covariance_matrix(parameters_of(state.particles))
                cov = jnp.atleast_2d(cov)
                scaled_cov = cov * (config.random_walk_sigma**2)
                return add_independence_params(
                    extend_params({"cov": scaled_cov}),  # type: ignore[arg-type]
                    parameters_of(state.particles),
                )

            return smc_step_fn, mcmc_init_fn, init_params, fixed_sigma_update_fn  # type: ignore[return-value]

        # --- Adaptive step size path ---
        logger.info(
            f"Adaptive step size enabled: target acceptance rate = "
            f"{config.target_acceptance_rate}"
        )

        if config.n_pretune_steps > 0:
            logger.info(
                f"Pretuning step size with {config.n_pretune_steps} pilot steps on the "
                "prior (lambda=0), so a poorly-chosen random_walk_sigma self-corrects "
                "before annealing starts..."
            )
            pretune_key = jax.random.PRNGKey(self._seed)
            initial_scale = self._pretune_scale(
                pretune_key,
                mcmc_step_fn,
                mcmc_init_fn,
                logprior_fn,
                initial_particles,
                n_particles,
                config.n_pretune_steps,
                config.target_acceptance_rate,
            )
            logger.info(
                f"Pretuning done: mean scale 1.0 -> {float(initial_scale.mean()):.4f}"
            )
        else:
            initial_scale = jnp.ones(n_particles)

        init_params = add_independence_params(
            {
                "cov": extend_params({"cov": init_cov})["cov"],  # type: ignore[arg-type]
                "scale": initial_scale,
            },
            initial_particles,
        )

        def adaptive_scale_update_fn(key, previous_params, state, info):
            """Adapt proposal covariance shape and per-particle step-size scale.

            The covariance shape/scale-by-sigma is recomputed from current particles exactly
            as in the non-adaptive path. On top of that, a per-particle multiplicative `scale`
            is adapted every annealing step via BlackJAX's `update_scale_from_acceptance_rate`
            (Roberts-Rosenthal / Robbins-Monro scheme), using the previous step's scale
            (threaded through by `persistent_inner_kernel_tuning`) and this step's realized
            acceptance rate, to hone in on `target_acceptance_rate`.
            """
            cov = particles_covariance_matrix(parameters_of(state.particles))
            cov = jnp.atleast_2d(cov)
            scaled_cov = cov * (config.random_walk_sigma**2)

            previous_scale = previous_params["scale"]
            # info.update_info.acceptance_rate has shape (n_particles, n_mcmc_steps): average
            # over the sub-steps taken within this annealing iteration to get one rate per
            # particle before adapting its scale.
            acceptance_rates = info.update_info.acceptance_rate.reshape(
                n_particles, -1
            ).mean(axis=-1)
            new_scale = update_scale_from_acceptance_rate(
                scales=previous_scale,
                acceptance_rates=acceptance_rates,
                target_acceptance_rate=config.target_acceptance_rate,
            )

            return add_independence_params(
                {
                    "cov": extend_params({"cov": scaled_cov})["cov"],  # type: ignore[arg-type]
                    "scale": new_scale,
                },
                parameters_of(state.particles),
            )

        return smc_step_fn, mcmc_init_fn, init_params, adaptive_scale_update_fn

    def _prior_box(self) -> BoxLogit:
        """The bounds of each flat parameter: those of a uniform prior, infinite for any other prior."""
        bounds: dict[str, tuple[float, float]] = {}

        def visit(prior: Prior) -> None:
            base = getattr(prior, "base_prior", None)
            if isinstance(base, list):
                for p in base:
                    visit(p)
                return
            lo, hi = getattr(prior, "xmin", None), getattr(prior, "xmax", None)
            for name in prior.parameter_names:
                if lo is None or hi is None:
                    bounds[name] = (-jnp.inf, jnp.inf)
                else:
                    bounds[name] = (float(lo), float(hi))

        visit(self.prior)
        lower = self._flatten_fn({k: jnp.asarray(v[0]) for k, v in bounds.items()})
        upper = self._flatten_fn({k: jnp.asarray(v[1]) for k, v in bounds.items()})
        return BoxLogit(lower, upper)

    def _mixed_kernel(
        self,
        loglikelihood_fn: Callable,
        initial_particles: Array,
        init_cov: Array,
        cache: bool,
        n_dim: int,
        config: SMCRandomWalkSamplerConfig,
    ) -> tuple[Callable, Callable]:
        """The MCMC move that is an independence move with probability ``independence_probability``
        and a random-walk move otherwise (see :mod:`...smc.independence`), and the function that adds
        the proposal fitted to the particles to the kernel parameters.

        Choosing the kind of move at random, independently of the state, gives a mixture of two
        Metropolis-Hastings kernels, each of which leaves the tempered target invariant. The proposal is
        computed for both kinds and the likelihood evaluated once, at the chosen one.
        """
        box = self._prior_box()
        p_ind, dof, scale_ind = (
            config.independence_probability,
            config.independence_dof,
            config.independence_scale,
        )
        logger.info(
            f"Independence moves: probability {p_ind}, Student-t with {dof} degrees of freedom, "
            f"scale {scale_ind}, in logit coordinates of the prior box"
        )

        def log_q(x: Array, mean: Array, chol: Array) -> Array:
            return student_t_log_density(
                box.to_z(x), mean, chol, dof
            ) + box.log_abs_dz_dx(x)

        def step(rng_key, state, logdensity_fn, **params):
            cov = params.get("cov", init_cov)
            rw_scale = params.get("scale", 1.0)
            mean, chol = params["ind_mean"], params["ind_chol"]
            k_choice, k_rw, k_ind, k_accept = jax.random.split(rng_key, 4)
            x = state.position[:n_dim] if cache else state.position
            use_ind = jax.random.uniform(k_choice) < p_ind
            x_rw = x + jax.random.multivariate_normal(
                k_rw, jnp.zeros_like(x), (rw_scale**2) * cov
            )
            x_ind = box.to_x(sample_student_t(k_ind, mean, chol, dof))
            x_new = jnp.where(use_ind, x_ind, x_rw)
            log_q_ratio = jnp.where(
                use_ind, log_q(x, mean, chol) - log_q(x_new, mean, chol), 0.0
            )
            position = jnp.append(x_new, loglikelihood_fn(x_new)) if cache else x_new
            logdensity = logdensity_fn(position)
            log_accept = logdensity - state.logdensity + log_q_ratio
            log_accept = jnp.where(jnp.isnan(log_accept), -jnp.inf, log_accept)
            accept = jnp.log(jax.random.uniform(k_accept)) < log_accept
            new_state = RWState(
                jnp.where(accept, position, state.position),
                # traced scalar, annotated as float in blackjax
                jnp.where(accept, logdensity, state.logdensity),  # type: ignore[arg-type]
            )
            info = MixedMoveInfo(
                acceptance_rate=jnp.exp(jnp.minimum(log_accept, 0.0)),
                is_accepted=accept,
                refreshed=accept & use_ind,
            )
            return new_state, info

        def add_independence_params(params: dict, particles: Array) -> dict:
            mean, chol = fit_proposal(particles, box, scale_ind, dof)
            return {**params, "ind_mean": mean[None], "ind_chol": chol[None]}

        return step, add_independence_params

    @staticmethod
    def _pretune_scale(
        key: Array,
        mcmc_step_fn: Callable,
        mcmc_init_fn: Callable,
        logprior_fn: Callable,
        initial_particles: Array,
        n_particles: int,
        n_pretune_steps: int,
        target_acceptance_rate: float,
    ) -> Array:
        """Calibrate a per-particle step-size scale via pilot Metropolis steps on the prior.

        Runs `n_pretune_steps` random-walk steps directly on the initial (prior) particles,
        targeting `logprior_fn` (valid since the tempered posterior at lambda=0 is the prior,
        so this needs no likelihood evaluation), adapting `scale` after every pilot step with
        the same Robbins-Monro update used during annealing. This lets a poorly-chosen initial
        `random_walk_sigma` self-correct before real sampling begins.
        """

        def single_particle_step(step_key, position, scale):
            state = mcmc_init_fn(position, logprior_fn)
            new_state, info = mcmc_step_fn(step_key, state, logprior_fn, scale=scale)
            return new_state.position, info.acceptance_rate

        def body_fn(_, carry):
            key, positions, scale = carry
            key, step_key = jax.random.split(key)
            step_keys = jax.random.split(step_key, n_particles)
            new_positions, acceptance_rates = jax.vmap(single_particle_step)(
                step_keys, positions, scale
            )
            new_scale = update_scale_from_acceptance_rate(
                scales=scale,
                acceptance_rates=acceptance_rates,
                target_acceptance_rate=target_acceptance_rate,
            )
            return key, new_positions, new_scale

        init_scale = jnp.ones(n_particles)
        init_carry = (key, initial_particles, init_scale)
        _, _, final_scale = jax.lax.fori_loop(0, n_pretune_steps, body_fn, init_carry)
        return final_scale
