r"""Data-tempering SMC with a likelihood-tempering fallback (YAML ``type: "smc-pp"``).

This is the hybrid of iterated batch importance sampling (IBIS, data tempering;
Chopin 2002) and adaptive likelihood tempering introduced in Wouters et al.
(2026), arXiv:2610.07975; see the documentation page on data tempering.

The posterior is first conditioned on the "background" likelihoods (everything
that is not an event source, e.g. radio timing or chiEFT) with ordinary SMC-RW.
The events of the event source (GW events or mock mass-radius observations) are
then added one at a time. Each new event only reweights the current, uniformly
weighted particles by its own log-likelihood, evaluated at a cost independent of
the catalog size (``evaluate_single_event``). While the effective sample size
stays at or above ``ess_threshold * n_particles`` the event is put in a queue and
the particles do not move. Once it drops below that threshold, or when the event
list is exhausted, all queued events are assimilated in one adaptive
likelihood-tempering run (:meth:`~jesterTOV.inference.samplers.blackjax.smc.base.BlackjaxSMCSampler._run_tempering`),
which starts from the current particles and targets the partial posterior
conditioned on all events seen so far. The tempered target only evaluates the
events it needs (``subset``), so the cost of a batch does not grow with the
number of events still to come.

The inner kernel is the SMC random walk. An event source must provide
``event_names``, ``evaluate``, ``evaluate_single_event`` and ``subset``; see
:data:`EVENT_LIKELIHOOD_TYPES`. Per-batch results are saved for inspection when
``save_intermediate_results`` is set; they cannot be used to resume a run.
"""

from __future__ import annotations

import time
import json
from pathlib import Path
from typing import Any, Callable

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from blackjax.smc.resampling import systematic
from jaxtyping import Array, Float, PRNGKeyArray

from jesterTOV.inference.base import (
    LikelihoodBase,
    Prior,
    BijectiveTransform,
    NtoMTransform,
)
from jesterTOV.inference.config.schema import (
    InferenceConfig,
    SMCPartialPosteriorsSamplerConfig,
)
from jesterTOV.inference.likelihoods.combined import CombinedLikelihood, ZeroLikelihood
from jesterTOV.inference.likelihoods.gw import (
    StackedConditionalGWLikelihood,
    StackedGWLikelihood,
)
from jesterTOV.inference.likelihoods.mock_mr import StackedMockMassRadiusLikelihood
from jesterTOV.inference.samplers.jester_sampler import SamplerOutput
from jesterTOV.inference.samplers.blackjax.base import BlackjaxSampler
from jesterTOV.inference.samplers.blackjax.smc.base import TemperingResult
from jesterTOV.inference.samplers.blackjax.smc.random_walk import (
    BlackJAXSMCRandomWalkSampler,
)
from jesterTOV.inference.samplers.blackjax.smc.rejuvenation import rejuvenate_particles
from jesterTOV.logging_config import get_logger

logger = get_logger("jester")

__all__ = [
    "BlackJAXIBISSampler",
    "EVENT_LIKELIHOOD_TYPES",
    "EventLikelihood",
    "split_event_and_background_likelihoods",
]

#: Likelihoods whose events smc-pp can assimilate one at a time.
EVENT_LIKELIHOOD_TYPES = (
    StackedGWLikelihood,
    StackedConditionalGWLikelihood,
    StackedMockMassRadiusLikelihood,
)
EventLikelihood = (
    StackedGWLikelihood
    | StackedConditionalGWLikelihood
    | StackedMockMassRadiusLikelihood
)


def split_event_and_background_likelihoods(
    likelihood: LikelihoodBase,
) -> tuple[LikelihoodBase, EventLikelihood]:
    """Split a (possibly combined) likelihood into its background and its event source.

    Parameters
    ----------
    likelihood : LikelihoodBase
        The output of ``create_combined_likelihood``: a single event source, or
        a ``CombinedLikelihood`` that contains exactly one.

    Returns
    -------
    background : LikelihoodBase
        Everything except the event source (``ZeroLikelihood`` if nothing is left).
    events : EventLikelihood
        The event source (one of :data:`EVENT_LIKELIHOOD_TYPES`), whose events
        are assimilated in the order of its ``event_names``.

    Raises
    ------
    ValueError
        If the likelihood contains no event source or more than one.
    """
    constituents: list[LikelihoodBase] = (
        list(likelihood.likelihoods_list)
        if isinstance(likelihood, CombinedLikelihood)
        else [likelihood]
    )

    sources = [c for c in constituents if isinstance(c, EVENT_LIKELIHOOD_TYPES)]
    if len(sources) != 1:
        raise ValueError(
            "smc-pp needs exactly one likelihood whose events are added one at a time: "
            "a 'gw' block (all events in one block) or a 'mock_mr' block. "
            f"Found {len(sources)}."
        )
    events = sources[0]

    background_list = [c for c in constituents if c is not events]
    background: LikelihoodBase
    if len(background_list) > 1:
        background = CombinedLikelihood(background_list)
    elif len(background_list) == 1:
        background = background_list[0]
    else:
        background = ZeroLikelihood()
    return background, events


def _np_logsumexp(x: np.ndarray) -> float:
    """Plain-NumPy logsumexp (max-shifted for numerical stability), avoiding
    a scipy dependency for this small, hot inner-loop computation."""
    x_max = np.max(x)
    return float(x_max + np.log(np.sum(np.exp(x - x_max))))


def _cheap_reweight_step(
    log_w: np.ndarray, event_loglik: np.ndarray, alpha: float, n_particles: int
) -> tuple[bool, float, np.ndarray, float | None]:
    """One event of the cheap-reweight walk: given the current running
    log-weights and one event's per-particle log-likelihood, compute the
    candidate ESS and decide accept/stop.

    Factored out of :func:`_cheap_reweight_walk` so that function (dense
    matrix, unit-tested in isolation in ``test_ibis_bookkeeping.py`` against
    analytic/brute-force ground truth) and
    :meth:`BlackJAXIBISSampler._cheap_reweight_walk_incremental` (evaluates
    one event's log-likelihood at a time, at flat cost, instead of a
    precomputed matrix -- see that method's docstring) share the exact same
    accept/stop rule rather than risking the two drifting apart.

    Parameters
    ----------
    log_w : np.ndarray
        Current running (un-normalized) log-weights, shape ``(n_particles,)``.
    event_loglik : np.ndarray
        This event's per-particle log-likelihood, shape ``(n_particles,)``.
    alpha : float
        ESS threshold fraction.
    n_particles : int
        Number of particles (``len(log_w)``, passed explicitly to avoid
        recomputing it every call).

    Returns
    -------
    accepted : bool
        Whether ``ess_fraction >= alpha`` -- i.e. whether this event can be
        cheaply absorbed.
    ess_fraction : float
        ESS fraction after tentatively adding this event.
    log_w_candidate : np.ndarray
        Running log-weights after tentatively adding this event (the caller
        should only carry this forward as the new ``log_w`` if ``accepted``).
    logZ_increment : float or None
        Cheap-reweight log-evidence increment if accepted, else ``None``.
    """
    log_w_candidate = log_w + event_loglik
    log_ess = 2 * _np_logsumexp(log_w_candidate) - _np_logsumexp(2 * log_w_candidate)
    ess_fraction = float(np.exp(log_ess)) / n_particles
    if ess_fraction < alpha:
        return False, ess_fraction, log_w_candidate, None
    logZ_increment = _np_logsumexp(log_w_candidate) - _np_logsumexp(log_w)
    return True, ess_fraction, log_w_candidate, logZ_increment


def _cheap_reweight_walk(
    event_matrix: np.ndarray, alpha: float
) -> tuple[int, np.ndarray, list[float], list[float]]:
    """Plain-NumPy walk deciding how many of ``event_matrix``'s columns
    (events, in assimilation order starting at column 0) can be cheaply
    absorbed by importance reweighting alone before ESS drops below
    ``alpha * n_particles``.

    Factored out as a standalone pure function (no JAX tracing, no sampler
    state) so it is unit-testable in isolation against analytic/brute-force
    ground truth.

    Parameters
    ----------
    event_matrix : np.ndarray
        Shape ``(n_particles, n_events_remaining)`` -- per-particle,
        per-event log-likelihoods for the events still to be assimilated, in
        assimilation order, for the current (unmoved) particle set.
    alpha : float
        ESS threshold fraction (the ``ess_threshold`` config field).

    Returns
    -------
    m : int
        Number of columns checked before stopping (see Notes) -- the batch
        the caller runs must absorb all ``m`` of them.
    log_w_final : np.ndarray
        Un-normalized running log-weights after accepting the checked
        columns that passed (excludes the failing column, if any -- see
        Notes). Shape ``(n_particles,)``. Diagnostic/testing use only; not
        used to weight the sampler's actual stored particles (see
        :meth:`BlackJAXIBISSampler.sample`'s docstring for why).
    ess_trace : list[float]
        ESS fraction computed for each of the ``m`` checked columns, in
        order.
    logZ_increment_trace : list[float]
        Cheap-reweight log-evidence increment for each *accepted*
        (ESS-passing) column among the ``m`` checked -- diagnostic only.

    Notes
    -----
    Walks columns 0, 1, 2, ... of ``event_matrix``. After tentatively adding
    each column to the running log-weights, checks ESS. Two ways to stop:

    - ESS drops below ``alpha * n_particles`` on column ``j``: stop, having
      accepted columns ``0..j-1`` (``j`` of them) plus checked (but not
      accepted) column ``j`` itself -- ``m = j + 1`` total columns checked;
      the caller's batch must cover all ``m`` of them (this is the event
      that "triggered" the batch).
    - Every column clears the threshold (no drop): ``m =
      event_matrix.shape[1]`` (all columns checked and accepted); the
      caller's batch must still cover all of them, per the algorithm's "run
      one final batch over the remaining tail" rule -- stored particles must
      always be real (moved), never raw importance-weighted ones.

    In both cases the caller runs exactly one real SMC batch over all ``m``
    checked columns -- this function only decides *how many* events belong
    in that batch; it never itself constitutes the final assimilation of any
    event.
    """
    n_particles, n_remaining = event_matrix.shape
    log_w = np.zeros(n_particles)
    ess_trace: list[float] = []
    logZ_increment_trace: list[float] = []

    for j in range(n_remaining):
        accepted, ess_fraction, log_w_candidate, logZ_increment = _cheap_reweight_step(
            log_w, event_matrix[:, j], alpha, n_particles
        )
        ess_trace.append(ess_fraction)

        if not accepted:
            return j + 1, log_w, ess_trace, logZ_increment_trace

        assert logZ_increment is not None  # accepted implies a real increment
        logZ_increment_trace.append(logZ_increment)
        log_w = log_w_candidate

    return n_remaining, log_w, ess_trace, logZ_increment_trace


def _event_config_type(event_likelihood: "EventLikelihood") -> str:
    """The ``likelihoods[].type`` of the config block that builds ``event_likelihood``."""
    return (
        "mock_mr"
        if isinstance(event_likelihood, StackedMockMassRadiusLikelihood)
        else "gw"
    )


def warm_start_particles(
    posterior: dict[str, Any],
    parameter_names: list[str],
    n_particles: int,
    key: PRNGKeyArray,
) -> dict[str, Array]:
    """Draw ``n_particles`` equally weighted particles from a stored posterior.

    Uses the full arrays (``<name>_full``) when the stored posterior was thinned to
    ``n_eos_samples``, and the stored ``weights`` (e.g. of nested sampling) when present.
    Rows are drawn by systematic resampling, so the parameters of a particle stay together.
    """
    missing = [name for name in parameter_names if name not in posterior]
    if missing:
        raise ValueError(f"warm_start_from posterior is missing parameter(s) {missing}")
    full = {
        name: np.asarray(posterior.get(f"{name}_full", posterior[name]))
        for name in parameter_names
    }
    n_source = len(full[parameter_names[0]])
    weights = posterior.get("weights_full", posterior.get("weights"))
    if weights is None or len(weights) != n_source:
        weights = np.ones(n_source)
    weights = np.asarray(weights, dtype=float)
    idx = systematic(key, jnp.asarray(weights / weights.sum()), n_particles)
    return {name: jnp.asarray(values)[idx] for name, values in full.items()}


def check_warm_start_config(
    prev_config: dict[str, Any], current_config: dict[str, Any], event_type: str
) -> None:
    """Check that a previous run can be the starting point of this smc-pp run.

    The previous run must not contain the event likelihood (``event_type``), and its other
    enabled likelihoods and its EOS must equal this run's; otherwise the posterior and the
    evidence would not be those of the other likelihoods. A different TOV block (e.g. the
    kernel backend instead of diffrax) only gives a warning.
    """

    def enabled(config: dict[str, Any]) -> list[dict[str, Any]]:
        return [lk for lk in config.get("likelihoods", []) if lk.get("enabled", True)]

    if any(lk["type"] == event_type for lk in enabled(prev_config)):
        raise ValueError(
            f"warm_start_from: the previous run already contains a {event_type!r} likelihood; "
            "it must be a run on the other likelihoods only."
        )

    def background(config: dict[str, Any]) -> list[str]:
        return sorted(
            json.dumps(lk, sort_keys=True, default=str)
            for lk in enabled(config)
            if lk["type"] != event_type
        )

    if background(prev_config) != background(current_config):
        raise ValueError(
            "warm_start_from: the other likelihoods of the previous run differ from this run's.\n"
            f"Previous: {background(prev_config)}\nCurrent: {background(current_config)}"
        )
    if prev_config.get("eos") != current_config.get("eos"):
        raise ValueError(
            "warm_start_from: the eos block of the previous run differs from this run's.\n"
            f"Previous: {prev_config.get('eos')}\nCurrent: {current_config.get('eos')}"
        )
    if prev_config.get("tov") != current_config.get("tov"):
        logger.warning(
            "warm_start_from: the tov block of the previous run differs from this run's "
            f"({prev_config.get('tov')} vs {current_config.get('tov')}). Fine for a different "
            "backend of the same solver; check otherwise."
        )


class BlackJAXIBISSampler(BlackjaxSampler):
    """IBIS (Chopin 2002) hybridized with likelihood tempering: assimilate
    events one at a time via cheap importance reweighting, falling back to a
    full adaptive-tempered-SMC batch whenever ESS would drop below
    ``ess_threshold * n_particles``. See the module docstring for the full
    algorithm and its relationship to vanilla IBIS / the superseded
    fractional-mask partial-posteriors-path implementation.

    Holds one inner :class:`BlackJAXSMCRandomWalkSampler` purely to reuse its
    ``_setup_mcmc_kernel``/``_run_tempering`` machinery (composition, not
    inheritance -- this sampler's own ``sample()`` loop is structurally
    nothing like a single lambda-anneal, so it does not subclass
    ``BlackjaxSMCSampler``).

    Parameters
    ----------
    likelihood : LikelihoodBase
        The full combined likelihood, as usual -- this sampler re-derives
        (background, event source) from it via
        :func:`split_event_and_background_likelihoods`.
    prior : Prior
        Prior object.
    sample_transforms : list[BijectiveTransform]
        Should be empty (works in prior space, like plain SMC).
    likelihood_transforms : list[NtoMTransform]
        N-to-M transforms applied before likelihood evaluation.
    config : SMCPartialPosteriorsSamplerConfig
        IBIS configuration.
    seed : int, optional
        Random seed (default: 0).
    """

    config: SMCPartialPosteriorsSamplerConfig
    background: LikelihoodBase
    stacked_gw: EventLikelihood
    event_names: list[str]
    metadata: dict
    final_state: Any | None
    _particles_flat: Array | None
    _weights: Array | None

    def __init__(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sample_transforms: list[BijectiveTransform],
        likelihood_transforms: list[NtoMTransform],
        config: SMCPartialPosteriorsSamplerConfig,
        seed: int = 0,
    ) -> None:
        super().__init__(likelihood, prior, sample_transforms, likelihood_transforms)
        if len(sample_transforms) > 0:
            logger.warning(
                "IBIS sampler received sample transforms. IBIS typically "
                "works best without sample transforms (in prior space). "
                "Proceeding anyway."
            )

        self.config = config
        self.background, self.stacked_gw = split_event_and_background_likelihoods(
            likelihood
        )
        self.event_names = self.stacked_gw.event_names
        self._seed = seed

        self._inner = BlackJAXSMCRandomWalkSampler(
            likelihood=self.background,
            prior=prior,
            sample_transforms=sample_transforms,
            likelihood_transforms=likelihood_transforms,
            config=config.inner,
            seed=seed,
        )

        self.metadata = {}
        self.final_state = None
        self._particles_flat = None
        self._weights = None
        self._jitted_single_event_particle_fn: Any = None

        # Populated by configure_intermediate_saving(), called externally
        # (run_inference.py) because this sampler doesn't otherwise have
        # access to the full InferenceConfig (only its own sampler
        # sub-config) or the output directory. Only consumed if
        # config.save_intermediate_results is True -- see
        # _save_intermediate_result.
        self._intermediate_save_config: InferenceConfig | None = None
        self._intermediate_save_outdir: Path | None = None
        self._intermediate_save_fixed_params: dict[str, float] = {}

        logger.info(
            f"Initializing BlackJAX IBIS sampler: {len(self.event_names)} "
            f"events to assimilate, ess_threshold={config.ess_threshold}, "
            f"{config.inner.n_particles} particles"
        )

    def _transform_to_likelihood_space(self, named_params: dict) -> dict:
        """Apply inverse sample transforms then forward likelihood
        transforms, mirroring ``_create_loglikelihood_fn_from_dict``'s exact
        convention (``blackjax/base.py``) -- needed here since IBIS calls
        ``self.background``/``self.stacked_gw`` directly rather than going
        through ``self.likelihood``."""
        named_params = dict(named_params)
        for transform in reversed(self.sample_transforms):
            named_params, _ = transform.inverse(named_params)
        for transform in self.likelihood_transforms:
            named_params = transform.forward(named_params)
        return named_params

    def _get_single_event_particle_fn(self) -> Callable[[Array, Array | int], Array]:
        """Jitted, particle-batched evaluator for ONE event's
        log-likelihood, selected by a dynamic index.

        Built once (lazily, on first call) and cached. Because
        ``event_index`` is passed as an ordinary (traced) argument rather
        than baked into the function at trace time, this compiles ONCE for
        the whole run and can then be called with any event index -- early
        in the catalog or late -- without retracing (see
        ``StackedGWLikelihood.evaluate_single_event``'s docstring). Used by
        :meth:`_cheap_reweight_walk_incremental` to check one event's ESS
        impact at a time, at flat, catalog-size-independent cost -- this
        replaces the previous ``_evaluate_particles`` approach, which
        computed a dense ``(n_particles, n_events)`` matrix over *every*
        stacked event via ``evaluate_per_event`` up front, even though the
        cheap-reweight walk usually only needs to check a handful of events
        before hitting the ESS threshold (see the module-level scaling note
        above, now resolved by this method).
        """
        if self._jitted_single_event_particle_fn is None:

            def per_particle_single_event_loglik(
                x_flat: Array, event_index: Array | int
            ) -> Float:
                named_params = self._unflatten_fn(x_flat)
                transformed = self._transform_to_likelihood_space(named_params)
                return self.stacked_gw.evaluate_single_event(transformed, event_index)

            def fn(particles_flat: Array, event_index: Array | int) -> Array:
                return jax.lax.map(
                    lambda x_flat: per_particle_single_event_loglik(
                        x_flat, event_index
                    ),
                    particles_flat,
                    batch_size=self.config.particle_batch_size,
                )

            self._jitted_single_event_particle_fn = jax.jit(fn)
        return self._jitted_single_event_particle_fn

    def _load_warm_start(self, key: PRNGKeyArray) -> tuple[Array, float]:
        """Particles and logZ from the posterior of ``config.warm_start_from``.

        Replaces the initial SMC run on the background likelihoods. Sets up the inner
        sampler's flatten utilities, which that run would otherwise have created.
        """
        from jesterTOV.inference.result import InferenceResult

        path = self.config.warm_start_from
        assert path is not None
        if self._inner.sample_transforms:
            raise ValueError("warm_start_from does not support sample transforms")
        logger.info(f"smc-pp: starting from the posterior in {path}")
        previous = InferenceResult.load(path)
        if self._intermediate_save_config is not None:
            check_warm_start_config(
                previous.config_dict,
                self._intermediate_save_config.model_dump(),
                _event_config_type(self.stacked_gw),
            )
        else:
            logger.warning(
                "warm_start_from: no run config given (configure_intermediate_saving), so "
                "the likelihoods of the previous run are not checked against this run's."
            )
        n_particles = self.config.inner.n_particles
        position = warm_start_particles(
            previous.posterior, list(self.prior.parameter_names), n_particles, key
        )
        self._inner._create_flatten_unflatten_utilities(position)
        assert self._inner._flatten_fn is not None
        particles_flat = jax.vmap(self._inner._flatten_fn)(position)
        logZ = float(previous.metadata.get("logZ", 0.0))
        logger.info(
            f"smc-pp: {n_particles} particles resampled from the previous posterior, "
            f"previous logZ = {logZ:.3f}"
        )
        return particles_flat, logZ

    def _events_in_next_batch(
        self,
        particles_flat: Float[Array, "n_particles n_dim"],
        start: int,
    ) -> tuple[int, list[float], list[float]]:
        """Number of events, counted from ``start``, that the next likelihood-tempering run adds.

        With ``add_events: all_at_once`` these are all remaining events, and no event is
        evaluated beforehand. With ``one_by_one`` the events are reweighted one at a time until
        the ESS drops below ``ess_threshold`` (:meth:`_cheap_reweight_walk_incremental`).
        Returns the same tuple as that method.
        """
        if self.config.add_events == "all_at_once":
            return len(self.event_names) - start, [], []
        return self._cheap_reweight_walk_incremental(
            particles_flat, start, self.config.ess_threshold
        )

    def _cheap_reweight_walk_incremental(
        self,
        particles_flat: Float[Array, "n_particles n_dim"],
        start: int,
        alpha: float,
    ) -> tuple[int, list[float], list[float]]:
        """Event-by-event version of :func:`_cheap_reweight_walk`.

        Evaluates one event's per-particle log-likelihood at a time (via
        :meth:`_get_single_event_particle_fn`, flat O(1 event) cost)
        instead of precomputing a dense matrix over every remaining event,
        so a walk that stops after a handful of events never pays for the
        rest of the catalog -- and genuinely never computes an event past
        the one that triggers the stop. Uses the exact same accept/stop
        rule as :func:`_cheap_reweight_walk` (via the shared
        :func:`_cheap_reweight_step` helper), so behaviour (which/how many
        events get absorbed) is unchanged; only the cost profile is. Also
        logs ESS and this single step's wall-clock runtime after each event,
        via the jester logger, for live monitoring of long-running catalogs.

        Parameters
        ----------
        particles_flat : Array
            Current (unmoved) particle set, shape ``(n_particles, n_dim)``.
        start : int
            Index into ``self.event_names`` of the first not-yet-assimilated
            event to check.
        alpha : float
            ESS threshold fraction (the ``ess_threshold`` config field).

        Returns
        -------
        m : int
            Number of events checked (relative to ``start``) -- same
            semantics as :func:`_cheap_reweight_walk`'s ``m``.
        ess_trace : list[float]
            ESS fraction for each checked event, in order.
        logZ_increment_trace : list[float]
            Cheap-reweight log-evidence increment for each *accepted* event.
        """
        single_event_fn = self._get_single_event_particle_fn()
        n_particles = particles_flat.shape[0]
        n_total_events = len(self.event_names)
        n_to_check = n_total_events - start
        log_w = np.zeros(n_particles)
        ess_trace: list[float] = []
        logZ_increment_trace: list[float] = []

        j = start
        while j < n_total_events:
            step_start = time.time()
            event_loglik = np.asarray(single_event_fn(particles_flat, j))
            accepted, ess_fraction, log_w_candidate, logZ_increment = (
                _cheap_reweight_step(log_w, event_loglik, alpha, n_particles)
            )
            step_time = time.time() - step_start
            logger.info(
                f"IBIS cheap-reweight event {j - start + 1}/{n_to_check} "
                f"[{self.event_names[j]}]: ESS={ess_fraction * 100:5.1f}% | "
                f"t={step_time:.3f}s"
            )
            ess_trace.append(ess_fraction)

            if not accepted:
                return j - start + 1, ess_trace, logZ_increment_trace

            assert logZ_increment is not None  # accepted implies a real increment
            logZ_increment_trace.append(logZ_increment)
            log_w = log_w_candidate
            j += 1

        return j - start, ess_trace, logZ_increment_trace

    def _make_batch_logprior_fn(self, absorbed_upto: int) -> Callable[[Array], float]:
        """``prior(theta) + jacobian + L_always_on(theta) + sum_{j<absorbed_upto} log L_j(theta)``,
        evaluated at arbitrary flat ``theta`` (not just the current
        particles) -- required since ``_run_tempering``'s inner MCMC kernel
        proposes new theta during annealing and must evaluate this there
        too. ``absorbed_upto`` is a static Python int, safely closed over
        per batch.

        Builds ``self.stacked_gw.subset(event_names[:absorbed_upto])`` once
        here (i.e. once per batch, not once per tempering step/MCMC step --
        this closure itself is only constructed once per batch by
        ``sample()``), so the returned ``flat_fn`` costs O(absorbed_upto)
        events per call instead of O(len(self.event_names)): it never
        evaluates the not-yet-absorbed events this batch doesn't need. See
        ``StackedGWLikelihood.subset()`` and the module-level scaling note
        above for why this matters."""
        logprior_dict = self._create_logprior_fn_from_dict()
        absorbed_gw = (
            self.stacked_gw.subset(self.event_names[:absorbed_upto])
            if absorbed_upto > 0
            else None
        )

        def flat_fn(x_flat: Array) -> float:
            named_params = self._unflatten_fn(x_flat)
            prior_val = logprior_dict(named_params)
            transformed = self._transform_to_likelihood_space(named_params)
            background_val = self.background.evaluate(transformed)
            if absorbed_gw is not None:
                absorbed_val = absorbed_gw.evaluate(transformed)
            else:
                absorbed_val = 0.0
            return prior_val + background_val + absorbed_val

        return flat_fn

    def _make_batch_cache_fn(self, start: int, stop: int) -> Callable[[Array], Array]:
        """``(log L_background + sum_{j<start} log L_j, sum_{start<=j<stop} log L_j)`` at flat
        ``theta``, from one transform (one EOS and TOV solve).

        The ``cache_fn`` of :meth:`BlackjaxSMCSampler._run_tempering`: the first value is the
        fixed part of the batch's lambda=0 target, the second the part tempered in.
        """
        absorbed = (
            self.stacked_gw.subset(self.event_names[:start]) if start > 0 else None
        )
        queued = self.stacked_gw.subset(self.event_names[start:stop])

        def flat_fn(x_flat: Array) -> Array:
            transformed = self._transform_to_likelihood_space(
                self._unflatten_fn(x_flat)
            )
            fixed = self.background.evaluate(transformed)
            if absorbed is not None:
                fixed = fixed + absorbed.evaluate(transformed)
            return jnp.stack(
                [jnp.asarray(fixed), jnp.asarray(queued.evaluate(transformed))]
            )

        return flat_fn

    def _make_batch_loglikelihood_fn(
        self, start: int, stop: int
    ) -> Callable[[Array], float]:
        """``sum_{start <= j < stop} log L_j(theta)``, evaluated at arbitrary
        flat ``theta``. ``start``/``stop`` are static Python ints, safely
        closed over per batch.

        Builds ``self.stacked_gw.subset(event_names[start:stop])`` once here
        (once per batch -- same reasoning as ``_make_batch_logprior_fn``),
        so the returned ``flat_fn`` costs O(stop - start) events per call
        instead of O(len(self.event_names))."""
        batch_gw = self.stacked_gw.subset(self.event_names[start:stop])

        def flat_fn(x_flat: Array) -> float:
            named_params = self._unflatten_fn(x_flat)
            transformed = self._transform_to_likelihood_space(named_params)
            return batch_gw.evaluate(transformed)  # type: ignore[return-value]

        return flat_fn

    def configure_intermediate_saving(
        self,
        full_config: InferenceConfig,
        outdir: str | Path,
        fixed_params: dict[str, float] | None = None,
    ) -> None:
        """Wire up context needed to save per-batch intermediate results.

        This sampler only receives its own sampler sub-config (``self.config``,
        a ``SMCPartialPosteriorsSamplerConfig``), not the full
        ``InferenceConfig`` or the run's output directory -- both are needed
        to build and save an ``InferenceResult`` snapshot after each IBIS
        batch (see ``_save_intermediate_result``). Call this (from
        ``run_inference.py``, right after ``create_sampler``) before
        ``sample()`` if ``config.sampler.save_intermediate_results`` is
        ``True``; harmless no-op setup otherwise.

        Parameters
        ----------
        full_config : InferenceConfig
            The complete run configuration (serialized into each
            intermediate result's metadata, exactly as for the final
            ``results.h5``).
        outdir : str or Path
            Run output directory. Intermediate results are saved under
            ``outdir/substep_results/``.
        fixed_params : dict[str, float] | None, optional
            Parameters pinned to constant values during inference, stored
            in each intermediate result's metadata like the final result.
        """
        self._intermediate_save_config = full_config
        self._intermediate_save_outdir = Path(outdir)
        self._intermediate_save_fixed_params = fixed_params or {}

    def _build_metadata(
        self,
        n_particles: int,
        n_events_so_far: int,
        n_batches_so_far: int,
        batch_boundaries_so_far: list[int],
        alpha: float,
        logZ_so_far: float,
        per_event_ess_trace_so_far: list[float],
        per_event_logZ_increment_trace_so_far: list[float],
        cumulative_logZ_history_so_far: list[float],
        elapsed_seconds: float,
    ) -> dict[str, Any]:
        """Build the sampler metadata dict, for either an intermediate or the
        final snapshot of the run.

        Factored out of ``sample()`` so that ``_save_intermediate_result``
        can build a metadata dict describing "the run as if it stopped after
        this batch" using the exact same shape/keys as the real final
        metadata -- required for it to be accepted by
        ``InferenceResult.from_sampler`` (which reads several
        ``blackjax_smc_ibis``-specific keys, see ``result.py``).
        """
        return {
            "sampler": "blackjax_smc_ibis",
            "n_particles": n_particles,
            "n_events": n_events_so_far,
            "n_batches": n_batches_so_far,
            "batch_boundaries": list(batch_boundaries_so_far),
            "ess_threshold": alpha,
            "logZ": float(logZ_so_far),
            "logZ_err": 0.0,
            "cheap_reweight_ess_history": list(per_event_ess_trace_so_far),
            "cheap_reweight_logZ_increment_history": list(
                per_event_logZ_increment_trace_so_far
            ),
            "cumulative_logZ_history": list(cumulative_logZ_history_so_far),
            "sampling_time_seconds": elapsed_seconds,
        }

    def _save_intermediate_result(
        self,
        particles_flat: Array,
        n_particles: int,
        batch_key: str,
        event_names_so_far: list[str],
        batch_result: TemperingResult,
        metadata_so_far: dict[str, Any],
        elapsed_seconds: float,
    ) -> None:
        """Save an ``InferenceResult`` snapshot of the posterior after an
        IBIS batch, including derived EOS quantities from the TOV solver --
        exactly mirroring what ``run_inference.py`` does for the final
        result, just run mid-loop on the current particles instead of the
        fully-assimilated ones.

        Unlike the superseded fractional-mask partial-posteriors sampler,
        no separate resampling step is needed here: ``particles_flat`` is
        already ``batch_result.particles_flat``, i.e. uniformly weighted
        (post terminal resample-to-uniform-weights) straight out of
        ``_run_tempering`` -- see ``TemperingResult``'s docstring.

        Requires ``configure_intermediate_saving()`` to have been called;
        otherwise this logs a warning and does nothing (rather than
        raising, since ``config.save_intermediate_results`` is read from
        the sampler's own config and could be enabled without the caller
        having wired up the extra context this needs).

        Parameters
        ----------
        particles_flat : Array
            This batch's final (moved, uniformly-weighted) particle set.
        n_particles : int
            Number of particles.
        batch_key : str
            This batch's sequential ``batch_<NN>`` key (see ``sample()``),
            used as the intermediate result's filename
            (``results_<batch_key>.h5``).
        event_names_so_far : list[str]
            Events assimilated up to and including this batch.
        batch_result : TemperingResult
            This batch's ``_run_tempering`` output, reused as
            ``self.final_state`` for the snapshot.
        metadata_so_far : dict[str, Any]
            Metadata dict from ``_build_metadata``, describing the run as if
            it stopped after this batch.
        elapsed_seconds : float
            Wall-clock time elapsed since sampling started.
        """
        if self._intermediate_save_config is None:
            logger.warning(
                "config.save_intermediate_results is True but "
                "configure_intermediate_saving() was never called on this "
                "sampler -- skipping intermediate result saving. "
                "(run_inference.py should call it automatically; this is "
                "expected only if the sampler is being driven manually.)"
            )
            return

        logger.info(
            "Postprocessing and saving intermediate run results "
            f"({batch_key}: events {event_names_so_far})..."
        )

        # Temporarily swap in this batch's particles/weights/metadata so
        # get_samples()/get_log_prob()/get_sampler_output() -- and thus
        # InferenceResult.from_sampler, which is driven entirely through
        # those methods -- report this batch's state. Restored in `finally`
        # so the real end-of-run assignment in sample() (and any other
        # caller inspecting these attributes) is unaffected.
        prev_particles_flat = self._particles_flat
        prev_weights = self._weights
        prev_final_state = self.final_state
        prev_metadata = self.metadata
        self._particles_flat = particles_flat
        self._weights = jnp.ones(n_particles) / n_particles
        self.final_state = batch_result
        self.metadata = metadata_so_far
        try:
            from jesterTOV.inference.result import InferenceResult

            result = InferenceResult.from_sampler(
                sampler=self,
                config=self._intermediate_save_config,
                runtime=elapsed_seconds,
                fixed_params=self._intermediate_save_fixed_params,
            )
            result.add_eos_from_transform(
                transform=self.likelihood_transforms[0],
                n_eos_samples=self.config.n_eos_samples,
                batch_size=self.config.log_prob_batch_size,
            )
            assert self._intermediate_save_outdir is not None
            substep_outdir = self._intermediate_save_outdir / "substep_results"
            substep_outdir.mkdir(parents=True, exist_ok=True)
            result_path = substep_outdir / f"results_{batch_key}.h5"
            result.save(result_path)
        finally:
            self._particles_flat = prev_particles_flat
            self._weights = prev_weights
            self.final_state = prev_final_state
            self.metadata = prev_metadata

    def sample(self, key: PRNGKeyArray) -> None:
        """Run the IBIS outer loop until all events are assimilated.

        Evidence bookkeeping note: only the initial prior->background fold-in
        (step 1 below) and each real SMC batch's own ``logZ`` contribute to
        the official running total (``self.metadata["logZ"]``). The
        cheap-reweight walk's own per-event log-evidence increments
        (``_cheap_reweight_walk``'s ``logZ_increment_trace``, stored in
        ``self.metadata["cheap_reweight_logZ_increment_history"]``) are
        diagnostic-only and are deliberately *not* summed into the total:
        every queued span of cheap-reweighted events is always eventually
        redone via a real batch (triggered either by an ESS drop or by
        reaching the end of the event list -- see the module docstring),
        which recomputes an unbiased evidence increment for that exact same
        span via properly annealed resample-move steps. Since both are valid
        unbiased estimators of the *same* ratio, summing both would double
        count; the batch's estimate is used because it is the one actually
        backed by moved (not just reweighted) particles.
        """
        logger.info("Starting BlackJAX IBIS sampling...")
        start_time = time.time()

        # 1. Establish p_0 = prior x L_always_on via the inner SMC-RW
        # sampler's own unmodified sample() -- this IS one full tempered
        # anneal (prior -> prior*background), so no bespoke code is needed
        # for "folding in" the always-on likelihood.
        key, subkey = jax.random.split(key)
        if self.config.warm_start_from is not None:
            particles_flat, logZ_cumulative = self._load_warm_start(subkey)
        else:
            self._inner.sample(subkey)
            assert self._inner._particles_flat is not None
            particles_flat = self._inner._particles_flat
            logZ_cumulative = float(self._inner.metadata["logZ"])
        self._unflatten_fn = self._inner._unflatten_fn
        self._flatten_fn = self._inner._flatten_fn

        n = 0
        n_total_events = len(self.event_names)
        n_particles = self.config.inner.n_particles
        alpha = self.config.ess_threshold

        n_batches = 0
        batch_boundaries: list[int] = [0]
        per_event_ess_trace: list[float] = []
        per_event_logZ_increment_trace: list[float] = []
        cumulative_logZ_history: list[float] = []
        last_batch_result: TemperingResult | None = None
        last_cache_fn: Callable[[Array], Array] | None = None
        split_cache = (
            bool(getattr(self.config.inner, "cache_loglikelihood", False))
            and not self._inner.sample_transforms
        )
        _logprior_dict = self._create_logprior_fn_from_dict()

        def bare_logprior_fn(x_flat: Array) -> float:
            return _logprior_dict(self._unflatten_fn(x_flat))

        while n < n_total_events:
            m_batch, ess_trace, logZ_increment_trace = self._events_in_next_batch(
                particles_flat, n
            )
            per_event_ess_trace.extend(ess_trace)
            per_event_logZ_increment_trace.extend(logZ_increment_trace)
            # Pad to one diagnostic entry per checked event: the (at most
            # one) event that triggered the batch has no cheap-reweight
            # increment, since it was never accepted (see
            # _cheap_reweight_walk's docstring).
            while len(per_event_logZ_increment_trace) < len(per_event_ess_trace):
                per_event_logZ_increment_trace.append(float("nan"))

            n_next = n + m_batch
            logger.info(
                f"IBIS batch {n_batches + 1}: assimilating events "
                f"{n}..{n_next - 1} ({m_batch} events) "
                f"[{', '.join(self.event_names[n:n_next])}]"
            )

            loglikelihood_fn_batch = self._make_batch_loglikelihood_fn(n, n_next)
            if split_cache:
                # One EOS + TOV solve per move gives both the fixed part (background and
                # absorbed events) and the queued events; the SMC prior is the bare prior.
                logprior_fn_batch = bare_logprior_fn
                cache_fn_batch = self._make_batch_cache_fn(n, n_next)
            else:
                logprior_fn_batch = self._make_batch_logprior_fn(absorbed_upto=n)
                cache_fn_batch = None

            key, batch_key = jax.random.split(key)
            batch_result = self._inner._run_tempering(
                batch_key,
                particles_flat,
                logprior_fn_batch,
                loglikelihood_fn_batch,
                cache_fn=cache_fn_batch,
            )
            last_cache_fn = cache_fn_batch
            particles_flat = batch_result.particles_flat
            last_batch_result = batch_result

            batch_logZ = float(batch_result.metadata["logZ"])
            base_cumulative = logZ_cumulative
            logZ_cumulative += batch_logZ
            # Display-only per-event cumulative logZ: split this batch's
            # total increment evenly across its m_batch events (the only
            # exact per-event granularity is unavailable once a whole batch
            # anneals jointly). metadata["logZ"] stays exact.
            per_event_increment = batch_logZ / m_batch
            for k in range(1, m_batch + 1):
                cumulative_logZ_history.append(
                    base_cumulative + per_event_increment * k
                )

            n_batches += 1
            batch_boundaries.append(n_next)

            if self.config.save_intermediate_results:
                batch_label = f"batch_{n_batches:02d}"
                metadata_so_far = self._build_metadata(
                    n_particles=n_particles,
                    n_events_so_far=n_next,
                    n_batches_so_far=n_batches,
                    batch_boundaries_so_far=batch_boundaries,
                    alpha=alpha,
                    logZ_so_far=logZ_cumulative,
                    per_event_ess_trace_so_far=per_event_ess_trace,
                    per_event_logZ_increment_trace_so_far=per_event_logZ_increment_trace,
                    cumulative_logZ_history_so_far=cumulative_logZ_history,
                    elapsed_seconds=time.time() - start_time,
                )
                self._save_intermediate_result(
                    particles_flat=particles_flat,
                    n_particles=n_particles,
                    batch_key=batch_label,
                    event_names_so_far=self.event_names[:n_next],
                    batch_result=batch_result,
                    metadata_so_far=metadata_so_far,
                    elapsed_seconds=time.time() - start_time,
                )

            n = n_next

        # 2. Final rejuvenation pass: fixed-target MCMC on the
        # fully-assimilated closed-form posterior (no further loglikelihood
        # needed -- everything is already folded into the logprior closure).
        assert last_batch_result is not None
        # With the split cache, the last update's kernel appends (fixed, queued) to each
        # proposal, so the rejuvenation targets bare prior + both cached values (which at the
        # end is the full posterior) and has to use the same cache_fn.
        if split_cache:
            final_logprior_fn = bare_logprior_fn
        else:
            final_logprior_fn = self._make_batch_logprior_fn(
                absorbed_upto=n_total_events
            )
        key, rejuv_key = jax.random.split(key)
        particles_flat = rejuvenate_particles(
            rejuv_key,
            particles_flat,
            logposterior_fn=final_logprior_fn,
            mcmc_step_fn=last_batch_result.mcmc_step_fn,
            mcmc_init_fn=last_batch_result.mcmc_init_fn,
            mcmc_parameters=last_batch_result.final_mcmc_parameters,
            n_steps=self.config.n_final_rejuvenation_steps,
            cache_fn=last_cache_fn,
        )

        self._particles_flat = particles_flat
        self._weights = jnp.ones(n_particles) / n_particles
        self.final_state = last_batch_result
        self.metadata = self._build_metadata(
            n_particles=n_particles,
            n_events_so_far=n_total_events,
            n_batches_so_far=n_batches,
            batch_boundaries_so_far=batch_boundaries,
            alpha=alpha,
            logZ_so_far=logZ_cumulative,
            per_event_ess_trace_so_far=per_event_ess_trace,
            per_event_logZ_increment_trace_so_far=per_event_logZ_increment_trace,
            cumulative_logZ_history_so_far=cumulative_logZ_history,
            elapsed_seconds=time.time() - start_time,
        )

    def plot_diagnostics(
        self, outdir: str | Path = ".", filename: str = "ibis_diagnostics.png"
    ) -> None:
        """Generate diagnostic plots for an IBIS sampling run.

        Creates a 2-panel figure showing cheap-reweight ESS vs. event index
        (with the ``ess_threshold`` line and batch-trigger points marked),
        and cumulative log Z vs. event index.

        Parameters
        ----------
        outdir : str or Path, optional
            Output directory for saving the plot (default: current directory)
        filename : str, optional
            Filename for the diagnostic plot (default: "ibis_diagnostics.png")
        """
        if self._particles_flat is None:
            logger.warning("No samples yet - run sample() first")
            return

        ess_history = self.metadata.get("cheap_reweight_ess_history", [])
        logZ_history = self.metadata.get("cumulative_logZ_history", [])
        batch_boundaries = self.metadata.get("batch_boundaries", [])
        alpha = self.metadata.get("ess_threshold", self.config.ess_threshold)

        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        fig.suptitle("IBIS Diagnostics", fontsize=14, fontweight="bold")

        event_idx = range(len(ess_history))
        ess_percent = [e * 100 for e in ess_history]
        axes[0].plot(event_idx, ess_percent, "g-o", linewidth=2, markersize=3)
        axes[0].axhline(
            y=alpha * 100,
            color="black",
            linestyle="--",
            alpha=0.5,
            linewidth=1.5,
            label=f"Threshold ({alpha * 100:.0f}%)",
        )
        for b in batch_boundaries[1:]:
            axes[0].axvline(x=b - 1, color="red", linestyle=":", alpha=0.6)
        axes[0].set_ylabel("Cheap-reweight ESS (%)", fontsize=12)
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(loc="best", fontsize=10)
        axes[0].set_ylim(0, 105)

        axes[1].plot(
            range(len(logZ_history)), logZ_history, "b-o", linewidth=2, markersize=3
        )
        for b in batch_boundaries[1:]:
            axes[1].axvline(x=b - 1, color="red", linestyle=":", alpha=0.6)
        axes[1].set_ylabel("Cumulative log Z", fontsize=12)
        axes[1].set_xlabel("Event index", fontsize=12)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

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
            Dictionary with parameter samples (transformed back to prior
            space) plus 'weights' and 'ess'.
        """
        if self._particles_flat is None or self._weights is None:
            raise RuntimeError("No samples available - run sample() first")

        particles_dict = jax.vmap(self._unflatten_fn)(self._particles_flat)

        for transform in reversed(self.sample_transforms):
            particles_list = []
            n_particles = len(self._particles_flat)
            for i in range(n_particles):
                particle_dict = {
                    name: particles_dict[name][i] for name in particles_dict.keys()
                }
                transformed_dict, _ = transform.inverse(particle_dict)
                particles_list.append(transformed_dict)
            particles_dict = {
                name: jnp.array([p[name] for p in particles_list])
                for name in particles_list[0].keys()
            }

        ess = float(jnp.sum(self._weights) ** 2 / jnp.sum(self._weights**2))
        particles_dict["weights"] = self._weights
        particles_dict["ess"] = ess  # type: ignore[assignment]

        return particles_dict

    def get_log_prob(self) -> Array:
        """Get log posterior probabilities (evaluated against the full,
        un-split ``self.likelihood`` -- background + all events).

        Returns
        -------
        Array
            Log posterior probability values (1D array)
        """
        if self._particles_flat is None:
            raise RuntimeError("No samples available - run sample() first")

        def compute_log_prob(particle_flat):
            x_dict = self._unflatten_fn(particle_flat)
            return self.posterior_from_dict(x_dict, {})

        log_probs = jax.lax.map(
            compute_log_prob,
            self._particles_flat,
            batch_size=self.config.log_prob_batch_size,
        )
        logger.info(f"Computed {len(log_probs)} log probability values")

        return log_probs

    def get_n_samples(self) -> int:
        """Get number of particles.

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
            - log_prob: Log posterior (full, un-split likelihood)
            - metadata: {"weights": Array, "ess": float}

        Raises
        ------
        RuntimeError
            If sampling has not been run yet.
        """
        if self._particles_flat is None:
            raise RuntimeError("No samples available. Run sample() first.")

        all_data = self.get_samples()

        samples: dict[str, Array] = {}
        metadata: dict[str, Any] = {}

        metadata_keys = {"weights", "ess"}
        for key, value in all_data.items():
            if key in metadata_keys:
                metadata[key] = value
            else:
                samples[key] = value

        log_prob = self.get_log_prob()

        return SamplerOutput(samples=samples, log_prob=log_prob, metadata=metadata)
