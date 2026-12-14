"""Base class for BlackJAX Sequential Monte Carlo (SMC) samplers.

This module provides BlackjaxSMCSampler, which implements shared SMC functionality
(adaptive tempering, particle management, result handling) and delegates
only the kernel-specific parts to subclasses.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, cast
import time
from pathlib import Path
import matplotlib.pyplot as plt

import jax
import jax.numpy as jnp
import numpy as np
import jax.random
from jaxtyping import Array, PRNGKeyArray

from jesterTOV.inference.base import (
    LikelihoodBase,
    Prior,
    BijectiveTransform,
    NtoMTransform,
)
from jesterTOV.inference.config.schema import SMCRandomWalkSamplerConfig
from jesterTOV.inference.samplers.jester_sampler import (
    SamplerOutput,
    jit_with_likelihood_data,
)
from jesterTOV.inference.samplers.blackjax.base import BlackjaxSampler
from jesterTOV.logging_config import get_logger

from blackjax import adaptive_tempered_smc
from blackjax.smc.base import SMCInfo
from blackjax.smc.inner_kernel_tuning import StateWithParameterOverride
from blackjax.smc.resampling import systematic
from blackjax.smc.tempered import TemperedSMCState

from jesterTOV.inference.samplers.blackjax.smc.persistent_inner_kernel_tuning import (
    persistent_inner_kernel_tuning,
)

logger = get_logger("jester")


@dataclass
class TemperingResult:
    """Result of one adaptive-tempered-SMC anneal (lambda: 0 -> 1).

    Returned by :meth:`BlackjaxSMCSampler._run_tempering`. Bundles everything
    a caller needs both to store results directly (plain ``smc-rw``
    use, via :meth:`BlackjaxSMCSampler.sample`) and to chain a further step
    targeting the same fixed final distribution (the IBIS sampler's final
    rejuvenation pass; see ``samplers/blackjax/smc/ibis.py``).

    Attributes
    ----------
    particles_flat : Array
        Final particle positions, shape (n_particles, n_dim), uniformly
        weighted (post terminal resample-to-uniform-weights).
    weights : Array
        Final particle weights, shape (n_particles,), all equal to
        1 / n_particles.
    mcmc_step_fn : Callable
        The MCMC step function used during this anneal (for reuse, e.g. by a
        subsequent rejuvenation pass targeting the same final distribution).
    mcmc_init_fn : Callable
        The MCMC init function used during this anneal.
    final_mcmc_parameters : dict
        The last tuned ``parameter_override`` (e.g. adapted proposal
        covariance/scale) from the end of annealing -- lets a caller reuse a
        properly-tuned kernel rather than re-deriving one from scratch.
    metadata : dict
        Same keys as :attr:`BlackjaxSMCSampler.metadata` (kernel_type,
        n_particles, n_mcmc_steps, target_ess, annealing_steps, final_ess,
        final_ess_percent, mean_ess, min_ess, mean_acceptance, logZ,
        logZ_err, loop_time_seconds, and the ``*_history`` lists).
    """

    particles_flat: Array
    weights: Array
    mcmc_step_fn: Callable
    mcmc_init_fn: Callable
    final_mcmc_parameters: dict
    metadata: dict


class BlackjaxSMCSampler(BlackjaxSampler):
    """Base class for BlackJAX Sequential Monte Carlo with adaptive tempering.

    This abstract base class implements all the shared SMC functionality
    (adaptive tempering, particle management, result handling) and delegates
    only the kernel-specific parts to subclasses.

    Key differences from parent BlackjaxSampler:
    - Adds flattening/unflattening utilities (SMC requires flat arrays)
    - Wraps dict-based functions from parent for flat array API
    - Implements full SMC sampling loop

    Subclasses must implement:
    - _setup_mcmc_kernel(): Return (mcmc_step_fn, mcmc_init_fn, init_params, mcmc_parameter_update_fn)
    - _get_kernel_name(): Return string name for logging/plotting

    Parameters
    ----------
    likelihood : LikelihoodBase
        Likelihood object with evaluate(params, data) method
    prior : Prior
        Prior object
    sample_transforms : list[BijectiveTransform]
        Should be empty for SMC (works in prior space)
    likelihood_transforms : list[NtoMTransform]
        N-to-M transforms applied before likelihood evaluation
    config : SMCRandomWalkSamplerConfig
        SMC configuration
    seed : int, optional
        Random seed (default: 0)

    Attributes
    ----------
    config : SMCRandomWalkSamplerConfig
        Sampler configuration
    final_state : Any | None
        Final SMC state (after sampling)
    metadata : dict
        Sampling metadata (ESS, time, etc.)
    _unflatten_fn : callable
        Function to convert flat arrays back to parameter dicts
    _flatten_fn : callable
        Function to convert parameter dicts to flat arrays
    _particles_flat : Array
        Final particle positions (flat arrays)
    _weights : Array
        Final particle weights
    """

    config: SMCRandomWalkSamplerConfig
    final_state: Any | None
    metadata: dict
    _unflatten_fn: Any  # Callable[[Array], dict]
    _flatten_fn: Any  # Callable[[dict], Array]
    _particles_flat: Array | None
    _weights: Array | None

    def __init__(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sample_transforms: list[BijectiveTransform],
        likelihood_transforms: list[NtoMTransform],
        config: SMCRandomWalkSamplerConfig,
        seed: int = 0,
    ) -> None:
        """Initialize BlackJAX SMC sampler."""
        super().__init__(likelihood, prior, sample_transforms, likelihood_transforms)

        self.config = config
        self.final_state = None
        # EOS outputs of the final particles, filled by get_log_prob when there are no sample transforms
        self.eos_outputs: dict[str, Array] | None = None
        self.metadata = {}
        self._unflatten_fn = None
        self._flatten_fn = None
        self._particles_flat = None
        self._weights = None
        self._seed = seed
        self._cache_loglikelihood = False

        # Validate that we don't have sample transforms (SMC works in prior space)
        if len(sample_transforms) > 0:
            logger.warning(
                "SMC sampler received sample transforms. SMC typically works best "
                "without sample transforms (in prior space). Proceeding anyway."
            )

        logger.info(
            f"Initializing BlackJAX SMC sampler with {self._get_kernel_name()} kernel"
        )
        logger.info(
            f"Configuration: {config.n_particles} particles, "
            f"{config.n_mcmc_steps} MCMC steps per tempering stage"
        )
        logger.info(f"Target ESS: {config.target_ess}")

    @abstractmethod
    def _setup_mcmc_kernel(
        self,
        logprior_fn: Callable,
        loglikelihood_fn: Callable,
        logposterior_fn: Callable,
        initial_particles: Array,
    ) -> tuple[Callable, Callable, dict, Callable]:
        """Setup kernel-specific components.

        Parameters
        ----------
        logprior_fn : Callable
            Log prior function for single particle (flat array)
        loglikelihood_fn : Callable
            Log likelihood function for single particle (flat array)
        logposterior_fn : Callable
            Log posterior function for single particle (flat array), for kernels that need it
        initial_particles : Array
            Initial particle positions (flat arrays, shape: (n_particles, n_dim))

        Returns
        -------
        tuple[Callable, Callable, dict, Callable]
            - mcmc_step_fn: MCMC step function
            - mcmc_init_fn: MCMC initialization function
            - init_params: Initial parameter dict for the kernel. Each value must already be
              shaped correctly for BlackJAX's shared-vs-unshared parameter dispatch
              (``blackjax.smc.from_mcmc.unshared_parameters_and_step_fn``): a leading dimension
              of 1 (e.g. via ``blackjax.smc.extend_params``) marks a parameter shared across all
              particles, any other leading dimension (e.g. ``(n_particles,)``) marks a parameter
              that varies per particle. This class no longer wraps init_params in
              ``extend_params`` itself, so subclasses that only have shared parameters must
              call ``extend_params`` themselves (as before).
            - mcmc_parameter_update_fn: Callable with signature
              ``(key, previous_parameter_override, new_state, info) -> new_parameter_override``.
              ``previous_parameter_override`` is the parameter dict that was actually used to
              produce ``new_state``/``info`` (as returned by this same function on the prior
              call, or ``init_params`` on the first call), enabling genuine recursive adaptation
              (Robbins-Monro, dual averaging, etc.) across annealing steps. See
              ``persistent_inner_kernel_tuning.py`` for why this is needed: plain
              ``blackjax.inner_kernel_tuning`` does not expose the previous parameters to this
              callback.
        """
        pass

    @abstractmethod
    def _get_kernel_name(self) -> str:
        """Return the kernel name for logging/plotting."""
        pass

    def sample(self, key: PRNGKeyArray) -> None:
        """Run SMC until λ = 1 (posterior).

        Parameters
        ----------
        key : PRNGKeyArray
            JAX random key

        Notes
        -----
        Initial particles are sampled from the prior internally. This is a
        thin wrapper around :meth:`_run_tempering`: it draws from the prior,
        builds the usual logprior_fn/loglikelihood_fn from self.prior/
        self.likelihood, then delegates the whole annealing loop to
        _run_tempering.
        """
        logger.info(f"Starting SMC sampling with {self._get_kernel_name()} kernel...")
        start_time = time.time()

        # Sample initial particles from prior
        key, subkey = jax.random.split(key)
        initial_position_dict: dict[str, Array] = self.prior.sample(
            subkey, self.config.n_particles
        )

        # Apply sample transforms if any
        for transform in self.sample_transforms:
            initial_position_list = []
            for i in range(self.config.n_particles):
                particle_dict = {
                    name: initial_position_dict[name][i]
                    for name in self.prior.parameter_names
                }
                transformed_dict, _ = transform.transform(particle_dict)
                initial_position_list.append(transformed_dict)
            # Reconstruct dict of arrays
            initial_position_dict = {
                name: jnp.array([p[name] for p in initial_position_list])
                for name in initial_position_list[0].keys()
            }

        # Create flatten/unflatten utilities
        self._create_flatten_unflatten_utilities(initial_position_dict)

        # Flatten all particles using the flatten function
        initial_position_flat = jax.vmap(self._flatten_fn)(initial_position_dict)

        # Ensure float dtype for compatibility
        if not jnp.issubdtype(initial_position_flat.dtype, jnp.floating):
            logger.warning(
                f"Converting initial_position_flat from {initial_position_flat.dtype} to float64"
            )
            initial_position_flat = initial_position_flat.astype(jnp.float64)

        # Create dict-based functions from parent class
        logprior_dict = self._create_logprior_fn_from_dict()
        loglikelihood_dict = self._create_loglikelihood_fn_from_dict()

        # Wrap for flat arrays (SMC requirement)
        logprior_fn = self._wrap_dict_fn_for_flat_arrays(logprior_dict)
        loglikelihood_fn = self._wrap_dict_fn_for_flat_arrays(loglikelihood_dict)

        # _run_tempering splits the key itself; passing it on unsplit keeps the random stream (and
        # so the posterior, bit for bit) of the smc-rw sampler from before _run_tempering existed.
        initial_loglikelihood = None
        if (
            getattr(self.config, "cache_loglikelihood", False)
            and not self.sample_transforms
        ):
            # The shared evaluator is compiled already for the startup check, so this costs no
            # extra compilation.
            initial_loglikelihood = self.evaluate_in_batches(
                jax.vmap(self._unflatten_fn)(initial_position_flat),
                self.config.log_prob_batch_size,
            ).log_likelihood
        result = self._run_tempering(
            key,
            initial_position_flat,
            logprior_fn,
            loglikelihood_fn,
            initial_loglikelihood=initial_loglikelihood,
        )

        self._particles_flat = result.particles_flat
        self._weights = result.weights
        self.metadata = result.metadata
        self.metadata["sampling_time_seconds"] = time.time() - start_time

    def _run_tempering(
        self,
        key: PRNGKeyArray,
        initial_particles_flat: Array,
        logprior_fn: Callable[[Array], float],
        loglikelihood_fn: Callable[[Array], float],
        initial_loglikelihood: Array | None = None,
        cache_fn: Callable[[Array], Array] | None = None,
    ) -> TemperingResult:
        """Run one adaptive-tempered-SMC anneal (lambda: 0 -> 1) from an
        arbitrary initial particle set and an arbitrary
        (logprior_fn, loglikelihood_fn) pair.

        This is the tempering-loop body factored out of :meth:`sample`
        (kernel setup through the terminal resample-to-uniform-weights step),
        so it can be reused by ``BlackJAXIBISSampler`` to run one SMC "batch"
        annealing a queued group of GW events into the posterior, starting
        from a real (not-necessarily-prior) particle set. ``logprior_fn`` and
        ``loglikelihood_fn`` are ordinary flat-array closures -- no
        assumption is made about what distributions they represent, the
        caller decides.

        Parameters
        ----------
        key : PRNGKeyArray
            JAX random key.
        initial_particles_flat : Array
            Initial particle positions, shape (n_particles, n_dim).
            ``initial_particles_flat.shape[0]`` must equal
            ``self.config.n_particles``.
        logprior_fn : Callable[[Array], float]
            Log prior/log-base-distribution function for a single flat
            particle (lambda=0 target).
        loglikelihood_fn : Callable[[Array], float]
            Log likelihood function -- the piece being annealed in,
            lambda: 0 -> 1 -- for a single flat particle.
        initial_loglikelihood : Array | None, optional
            ``loglikelihood_fn`` at the initial particles, shape (n_particles,). Only used when
            the log likelihood is cached in the particles (``cache_loglikelihood``); computed
            here with ``jax.lax.map`` when not given.
        cache_fn : Callable[[Array], Array] | None, optional
            Returns ``(log f, log L)`` for a single flat particle from one evaluation, where
            ``f`` is a fixed factor of the lambda=0 target. The target is then
            ``logprior_fn + log f + lambda * log L``, with ``logprior_fn`` the bare prior.
            smc-pp uses this so the expensive part (EOS and TOV) of ``f`` (the other
            likelihoods and the events already added) and of ``L`` (the queued events) is
            computed once per move. With ``cache_loglikelihood`` both values are cached in the
            particles; otherwise ``log f`` is added to ``logprior_fn``.

        Returns
        -------
        TemperingResult
        """
        start_time = time.time()

        # Cast the outputs of both functions to the particle dtype. A likelihood may compute in
        # float32 internally (e.g. GW flows with use_float32). blackjax derives the new weights
        # from the log likelihood alone, so a float32 log L (an IBIS batch made only of float32
        # GW events) would turn the weights into float32 and break the loop carry.
        _dtype = initial_particles_flat.dtype
        _raw_logprior_fn, _raw_loglikelihood_fn = logprior_fn, loglikelihood_fn
        logprior_fn = lambda x: jnp.asarray(_raw_logprior_fn(x)).astype(_dtype)  # type: ignore[assignment]  # noqa: E731
        loglikelihood_fn = lambda x: jnp.asarray(_raw_loglikelihood_fn(x)).astype(_dtype)  # type: ignore[assignment]  # noqa: E731
        bare_logprior_fn = logprior_fn
        if cache_fn is not None:
            _raw_cache_fn = cache_fn
            cache_fn = lambda x: jnp.asarray(_raw_cache_fn(x)).astype(
                _dtype
            )  # noqa: E731
            # The lambda = 0 target, for anything that needs it outside the cache.
            logprior_fn = lambda x: bare_logprior_fn(x) + cache_fn(x)[0]  # type: ignore[misc, index]  # noqa: E731

        # Create posterior for kernels that need it during setup
        logposterior_fn = lambda x: logprior_fn(x) + loglikelihood_fn(x)

        # Cached log L: each particle carries its log likelihood as one extra coordinate, written
        # by the MCMC move that produced it. blackjax's tempered SMC then reads it in the ESS
        # solver, the MCMC init and the reweighting instead of evaluating the likelihood three more
        # times per step (and compiling three more copies of it). Needs prior-space particles.
        self._cache_loglikelihood = (
            bool(getattr(self.config, "cache_loglikelihood", False))
            and not self.sample_transforms
        )

        n_dim = initial_particles_flat.shape[1]
        split_cache = self._cache_loglikelihood and cache_fn is not None

        # Setup kernel-specific components. With the split cache, the kernel's proposal appends
        # cache_fn(x_new), i.e. both cached values, instead of log L alone.
        mcmc_step_fn, mcmc_init_fn, init_params, mcmc_parameter_update_fn = (
            self._setup_mcmc_kernel(
                logprior_fn,
                cache_fn if split_cache and cache_fn is not None else loglikelihood_fn,
                logposterior_fn,
                initial_particles_flat,
            )
        )

        if split_cache:
            initial_cache = jax.lax.map(
                cache_fn,  # type: ignore[arg-type]
                initial_particles_flat,
                batch_size=self.config.log_prob_batch_size,
            )
            smc_particles = jnp.concatenate(
                [initial_particles_flat, jnp.asarray(initial_cache, dtype=_dtype)],
                axis=1,
            )
            smc_logprior_fn = (
                lambda x: bare_logprior_fn(x[:n_dim]) + x[n_dim]
            )  # noqa: E731
            smc_loglikelihood_fn = lambda x: x[n_dim + 1]  # noqa: E731
        elif self._cache_loglikelihood:
            if initial_loglikelihood is None:
                initial_loglikelihood = jax.lax.map(
                    loglikelihood_fn,
                    initial_particles_flat,
                    batch_size=self.config.log_prob_batch_size,
                )
            smc_particles = jnp.concatenate(
                [
                    initial_particles_flat,
                    jnp.asarray(
                        initial_loglikelihood, dtype=initial_particles_flat.dtype
                    )[:, None],
                ],
                axis=1,
            )
            smc_logprior_fn = lambda x: logprior_fn(x[:n_dim])  # noqa: E731
            smc_loglikelihood_fn = lambda x: x[n_dim]  # noqa: E731
        else:
            smc_particles = initial_particles_flat
            smc_logprior_fn = logprior_fn
            smc_loglikelihood_fn = loglikelihood_fn

        # Initialize SMC algorithm with kernel. init_params must already be shaped correctly
        # by _setup_mcmc_kernel (see its docstring) -- unlike plain blackjax.inner_kernel_tuning,
        # we do not blanket-wrap it in extend_params here, since kernels with per-particle
        # (unshared) parameters, such as an adaptive random-walk scale, must not have that
        # per-particle array collapsed into a single shared row.
        smc_alg = persistent_inner_kernel_tuning(
            smc_algorithm=adaptive_tempered_smc,
            logprior_fn=smc_logprior_fn,
            loglikelihood_fn=smc_loglikelihood_fn,
            mcmc_step_fn=mcmc_step_fn,
            mcmc_init_fn=mcmc_init_fn,
            resampling_fn=systematic,
            mcmc_parameter_update_fn=mcmc_parameter_update_fn,
            initial_parameter_value=init_params,
            target_ess=self.config.target_ess,
            num_mcmc_steps=self.config.n_mcmc_steps,
        )

        # Initialize SMC state
        key, subkey = jax.random.split(key)
        state = smc_alg.init(smc_particles, subkey)

        # Progress callback for live updates during sampling
        def progress_callback(
            step: int,
            tempering_param: float,
            ess: float,
            acceptance: float,
            log_evidence: float,
        ) -> None:
            """Print progress update after each annealing step (from the Python loop below)."""
            # Create progress bar
            bar_length = 30
            filled = int(tempering_param * bar_length)
            bar = "█" * filled + "░" * (bar_length - filled)

            # Compute elapsed time
            elapsed = time.time() - start_time
            hours, remainder = divmod(int(elapsed), 3600)
            minutes, seconds = divmod(remainder, 60)
            elapsed_str = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

            # Print update
            logger.info(
                f"Step {step:4d} | λ={tempering_param:.6f} | ESS={ess*100:5.1f}% | "
                f"Accept={acceptance*100:5.1f}% | logZ={log_evidence:8.3f} | t={elapsed_str} | {bar}"
            )

        # Define loop conditions with proper type hints
        # Carry is: (StateWithParameterOverride, key, step_count, tempering_param_history, ess_history, acceptance_history, log_evidence, log_evidence_history, refreshed_history)
        def cond_fn(
            carry: tuple[
                StateWithParameterOverride,
                PRNGKeyArray,
                int,
                Array,
                Array,
                Array,
                float,
                Array,
                Array,
            ]
        ) -> bool:
            state = carry[0]
            # Cast to proper type for type checker (runtime type is correct)
            sampler_state = cast(TemperedSMCState, state.sampler_state)
            # Type checker sees this as potentially returning Array, but at runtime
            # tempering_param is a scalar float, so comparison returns bool
            return sampler_state.tempering_param < 1  # type: ignore[return-value]

        def body_fn(
            carry: tuple[
                StateWithParameterOverride,
                PRNGKeyArray,
                int,
                Array,
                Array,
                Array,
                float,
                Array,
                Array,
            ]
        ):

            (
                state,
                key,
                step_count,
                tempering_param_history,
                ess_history,
                acceptance_history,
                log_evidence,
                log_evidence_history,
                refreshed_history,
            ) = carry
            key, subkey = jax.random.split(key, 2)
            state, info = smc_alg.step(subkey, state)
            # Cast to proper types for type checker (runtime types are correct)
            state = cast(StateWithParameterOverride, state)
            info = cast(SMCInfo, info)
            sampler_state = cast(TemperedSMCState, state.sampler_state)

            # Accumulate log evidence from log_likelihood_increment
            log_evidence = log_evidence + info.log_likelihood_increment

            # Compute ESS
            weights = sampler_state.weights
            ess_value = (
                jnp.sum(weights) ** 2 / jnp.sum(weights**2) / self.config.n_particles
            )

            # Extract acceptance rate
            # Note: update_info is kernel-specific NamedTuple, not fully typed in blackjax
            acceptance_rate = info.update_info.acceptance_rate.mean()  # type: ignore[attr-defined]
            # Fraction of particles that accepted an independence move in this step (fresh draws);
            # zero for kernels without independence moves.
            refreshed = getattr(info.update_info, "refreshed", None)
            refreshed_rate = (
                jnp.mean(jnp.any(refreshed.reshape(refreshed.shape[0], -1), axis=1))
                if refreshed is not None
                else jnp.zeros(())
            )

            # Update histories
            tempering_param_history = tempering_param_history.at[step_count].set(
                sampler_state.tempering_param
            )
            ess_history = ess_history.at[step_count].set(ess_value)
            acceptance_history = acceptance_history.at[step_count].set(acceptance_rate)
            refreshed_history = refreshed_history.at[step_count].set(refreshed_rate)
            log_evidence_history = log_evidence_history.at[step_count].set(log_evidence)

            return (
                state,
                key,
                step_count + 1,
                tempering_param_history,
                ess_history,
                acceptance_history,
                log_evidence,
                log_evidence_history,
                refreshed_history,
            )

        # Run SMC with JAX while_loop
        logger.info("=" * 70)
        logger.info("STARTING ADAPTIVE TEMPERING")
        logger.info("=" * 70)
        logger.info(f"Kernel: {self._get_kernel_name().upper()}")
        logger.info(f"Particles: {self.config.n_particles}")
        logger.info(f"MCMC steps per tempering: {self.config.n_mcmc_steps}")
        logger.info(f"Target ESS: {self.config.target_ess * 100:.0f}%")
        logger.info("Temperature progression: lambda = 0 (prior) -> 1 (posterior)")
        logger.info("Progress updates will be shown after each annealing step")
        logger.info("=" * 70)

        max_steps = 1000
        tempering_param_history = jnp.zeros(max_steps)
        ess_history = jnp.zeros(max_steps)
        acceptance_history = jnp.zeros(max_steps)
        log_evidence_history = jnp.zeros(max_steps)
        refreshed_history = jnp.zeros(max_steps)
        log_evidence = 0.0  # Initialize log evidence accumulator

        init_carry = (
            state,
            key,
            0,
            tempering_param_history,
            ess_history,
            acceptance_history,
            log_evidence,
            log_evidence_history,
            refreshed_history,
        )

        logger.info("Running SMC loop (this may take several minutes)...")
        loop_start_time = time.time()

        # One jitted annealing step, driven from Python. A host callback inside a lax.while_loop
        # (the progress printing) would keep JAX from storing the compiled loop in its persistent
        # cache; with seconds per step the host round trip per step costs nothing. The carry is
        # made of arrays from the start, so the step compiles once.
        # With data_as_arguments, the likelihood's data are arguments of the step, not constants.
        step_fn = jit_with_likelihood_data(body_fn, self.likelihood)
        self._step_fn = step_fn
        # jnp.array with an explicit dtype also drops weak types: a Python 0.0 for the log evidence is a weak
        # float64 that the step returns as a strong one, which made the second call recompile.
        carry = jax.tree_util.tree_map(
            lambda x: jnp.array(x, dtype=jnp.asarray(x).dtype), init_carry
        )
        while bool(cond_fn(carry)) and int(carry[2]) < max_steps:  # type: ignore[arg-type]
            carry = step_fn(carry)
            done = int(carry[2]) - 1
            progress_callback(
                done,
                float(cast(TemperedSMCState, carry[0].sampler_state).tempering_param),
                float(carry[4][done]),
                float(carry[5][done]),
                float(carry[6]),
            )
        (
            state,
            key,
            steps,
            tempering_param_history,
            ess_history,
            acceptance_history,
            log_evidence,
            log_evidence_history,
            refreshed_history,
        ) = carry

        loop_end_time = time.time()
        steps = int(steps)

        # Extract final particles
        # Cast to proper type for type checker (runtime type is correct)
        final_sampler_state = cast(TemperedSMCState, state.sampler_state)
        self._particles_flat = cast(Array, final_sampler_state.particles)
        if self._cache_loglikelihood:
            # Drop the cached columns; the result holds the parameters only.
            self._particles_flat = self._particles_flat[:, :n_dim]
        self._weights = final_sampler_state.weights
        self.final_state = state
        final_mcmc_parameters = state.parameter_override
        # In NumPy: jnp.unique would compile a program of its own in every run
        final_unique_fraction = float(
            np.unique(np.asarray(self._particles_flat), axis=0).shape[0]
            / self.config.n_particles
        )

        # Compute final ESS (weights guaranteed non-None after assignment above)
        assert self._weights is not None
        ess = jnp.sum(self._weights) ** 2 / jnp.sum(self._weights**2)

        # Resample to uniform weights so saved particles are i.i.d. draws from the target.
        key, resample_key = jax.random.split(key)
        resample_idx = systematic(resample_key, self._weights, self.config.n_particles)
        self._particles_flat = self._particles_flat[resample_idx]
        self._weights = jnp.ones(self.config.n_particles) / self.config.n_particles

        # Compute summary statistics
        mean_ess = float(jnp.mean(ess_history[:steps]))
        min_ess = float(jnp.min(ess_history[:steps]))
        mean_acceptance = float(jnp.mean(acceptance_history[:steps]))

        # FIXME: Need to implement a way to compute evidence error estimate
        log_evidence_err = 0.0  # Placeholder for now

        # Metadata (kernel name will be set by subclass)
        metadata = {
            "sampler": f"blackjax_smc_{self._get_kernel_name()}",
            "kernel_type": self._get_kernel_name(),
            "n_particles": self.config.n_particles,
            "n_mcmc_steps": self.config.n_mcmc_steps,
            "target_ess": self.config.target_ess,
            "annealing_steps": steps,
            "final_ess": float(ess),
            "final_ess_percent": float(ess / self.config.n_particles * 100),
            "mean_ess": mean_ess,
            "min_ess": min_ess,
            "mean_acceptance": mean_acceptance,
            "logZ": float(log_evidence),
            "logZ_err": float(log_evidence_err),
            "loop_time_seconds": loop_end_time - loop_start_time,
            "tempering_param_history": tempering_param_history[:steps].tolist(),
            "ess_history": ess_history[:steps].tolist(),
            "acceptance_history": acceptance_history[:steps].tolist(),
            "log_evidence_history": log_evidence_history[:steps].tolist(),
            "refreshed_history": refreshed_history[:steps].tolist(),
            "mean_refreshed": float(jnp.mean(refreshed_history[:steps])),
            "final_unique_fraction": final_unique_fraction,
        }

        return TemperingResult(
            particles_flat=self._particles_flat,
            weights=self._weights,
            mcmc_step_fn=mcmc_step_fn,
            mcmc_init_fn=mcmc_init_fn,
            final_mcmc_parameters=final_mcmc_parameters,
            metadata=metadata,
        )

    def plot_diagnostics(
        self, outdir: str | Path = ".", filename: str = "smc_diagnostics.png"
    ) -> None:
        """Generate diagnostic plots for SMC sampling run.

        Creates a 3-panel figure showing:
        - Temperature (lambda) progression from 0 to 1
        - Effective Sample Size (ESS) evolution
        - Acceptance rate evolution

        Parameters
        ----------
        outdir : str or Path, optional
            Output directory for saving the plot (default: current directory)
        filename : str, optional
            Filename for the diagnostic plot (default: "smc_diagnostics.png")

        Notes
        -----
        This method requires matplotlib to be installed. It should be called after
        sampling is complete (after calling `sample()`).
        """
        if self.final_state is None:
            logger.warning("No samples yet - run sample() first")
            return

        # Extract histories from metadata
        tempering_param_history = self.metadata["tempering_param_history"]
        ess_history = self.metadata["ess_history"]
        acceptance_history = self.metadata["acceptance_history"]
        n_steps = self.metadata["annealing_steps"]

        # Create figure with 3 subplots
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
        kernel_name = self._get_kernel_name().upper()
        fig.suptitle(
            f"SMC Diagnostics ({kernel_name} kernel)",
            fontsize=14,
            fontweight="bold",
        )

        # Plot 1: Lambda (temperature) progression
        axes[0].plot(range(n_steps), tempering_param_history, "b-o", linewidth=2)
        axes[0].set_ylabel(r"Inverse temperature $\lambda$", fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].axhline(y=0, color="black", linestyle="--", alpha=0.3, linewidth=1)
        axes[0].axhline(y=1, color="black", linestyle="--", alpha=0.3, linewidth=1)

        # Plot 2: ESS evolution
        ess_percent = [ess * 100 for ess in ess_history]
        axes[1].plot(range(n_steps), ess_percent, "g-o", linewidth=2)
        axes[1].axhline(
            y=self.config.target_ess * 100,
            color="black",
            linestyle="--",
            alpha=0.5,
            linewidth=1.5,
            label=f"Target ({self.config.target_ess*100:.0f}%)",
        )
        axes[1].set_ylabel("ESS (%)", fontsize=12)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(loc="best", fontsize=10)
        axes[1].set_ylim(0, 105)

        # Plot 3: Acceptance rate evolution
        acceptance_percent = [acc * 100 for acc in acceptance_history]
        axes[2].plot(
            range(n_steps),
            acceptance_percent,
            "orange",
            linestyle="-",
            marker="o",
            linewidth=2,
        )
        axes[2].set_ylabel("Acceptance Rate (%)", fontsize=12)
        axes[2].set_xlabel("Annealing Step", fontsize=12)
        axes[2].grid(True, alpha=0.3)
        axes[2].set_ylim(0, 105)

        plt.tight_layout()

        # Save figure
        outdir_path = Path(outdir)
        outdir_path.mkdir(parents=True, exist_ok=True)
        output_path = outdir_path / filename
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved diagnostic plot to {output_path}")
        plt.close(fig)

    def get_samples(self) -> dict:
        """Return final particle positions.

        Returns
        -------
        dict
            Dictionary with:
            - Parameter samples (transformed back to prior space)
            - 'weights': particle weights
            - 'ess': effective sample size
        """
        if (
            self.final_state is None
            or self._particles_flat is None
            or self._weights is None
        ):
            raise RuntimeError("No samples available - run sample() first")

        # Transform particles back to structured format
        assert self._particles_flat is not None
        assert self._weights is not None
        particles_dict = jax.vmap(self._unflatten_fn)(self._particles_flat)

        # Apply inverse sample transforms if any
        for transform in reversed(self.sample_transforms):
            particles_list = []
            n_particles = len(self._particles_flat)
            for i in range(n_particles):
                particle_dict = {
                    name: particles_dict[name][i] for name in particles_dict.keys()
                }
                transformed_dict, _ = transform.inverse(particle_dict)
                particles_list.append(transformed_dict)
            # Reconstruct dict of arrays
            particles_dict = {
                name: jnp.array([p[name] for p in particles_list])
                for name in particles_list[0].keys()
            }

        # Add weights and ESS to output
        particles_dict["weights"] = self._weights
        particles_dict["ess"] = self.metadata["final_ess"]

        return particles_dict

    def get_log_prob(self) -> Array:
        """Get log posterior probabilities from SMC.

        Returns
        -------
        Array
            Log posterior probability values (1D array)
            Note: At λ=1 (final tempering), these are true posterior values.
        """
        if self.final_state is None or self._particles_flat is None:
            raise RuntimeError("No samples available - run sample() first")

        assert self._particles_flat is not None

        particles = jax.vmap(self._unflatten_fn)(self._particles_flat)
        if self.sample_transforms:
            # The shared evaluator works in prior space; with sample transforms fall back to the posterior.
            log_probs = jax.lax.map(
                lambda p: self.posterior_from_dict(self._unflatten_fn(p), {}),
                self._particles_flat,
                batch_size=self.config.log_prob_batch_size,
            )
        else:
            # Same pass gives the EOS outputs of the particles, kept for the result instead of a second solve.
            log_probs, _, self.eos_outputs = self.evaluate_in_batches(
                particles, self.config.log_prob_batch_size
            )
        logger.info(f"Computed {len(log_probs)} log probability values")

        return log_probs

    def get_n_samples(self) -> int:
        """Get number of particles from SMC.

        Returns
        -------
        int
            Number of particles
        """
        if self._particles_flat is None:
            return 0

        return len(self._particles_flat)

    def get_sampler_output(self) -> SamplerOutput:
        """Get standardized sampler output.

        Returns
        -------
        SamplerOutput
            - samples: Parameter samples (dict of arrays, no weights/ess)
            - log_prob: Log posterior at λ=1 (final tempering)
            - metadata: {"weights": Array, "ess": float}

        Raises
        ------
        RuntimeError
            If sampling has not been run yet.
        """
        if self._particles_flat is None:
            raise RuntimeError("No samples available. Run sample() first.")

        # Get current samples dict (includes weights, ess)
        all_data = self.get_samples()

        # Separate parameters from metadata
        samples: dict[str, Array] = {}
        metadata: dict[str, Any] = {}

        metadata_keys = {"weights", "ess"}
        for key, value in all_data.items():
            if key in metadata_keys:
                metadata[key] = value
            else:
                samples[key] = value

        # Get log probabilities
        log_prob = self.get_log_prob()

        return SamplerOutput(
            samples=samples,
            log_prob=log_prob,
            metadata=metadata,
        )
