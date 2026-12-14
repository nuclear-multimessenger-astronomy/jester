r"""Mock mass-radius likelihood for testing and synthetic inference studies.

This module implements a Gaussian mock mass-radius likelihood, modelling a
synthetic observation of a neutron star as a bivariate normal distribution in
the (mass, radius) plane.  Its main purpose is to allow end-to-end tests of the
inference pipeline without requiring real observational data, and to support
mock-data studies where one wants to assess how well a hypothetical future
measurement would constrain the EOS.

The evaluation strategy mirrors :class:`~jesterTOV.inference.likelihoods.nicer.NICERLikelihood`:
masses are pre-sampled once from the joint distribution at initialisation (using
:class:`~jesterTOV.inference.base.prior.MultivariateGaussianPrior`), and at every
likelihood call the EOS M-R relation is used to predict the radius at each
pre-sampled mass.  The joint log-probability is then computed using the same
``MultivariateGaussianPrior.log_prob`` and averaged with the log-sum-exp trick.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jaxtyping import Array, Float

from jesterTOV.inference.base.likelihood import LikelihoodBase
from jesterTOV.inference.base.prior import MultivariateGaussianPrior
from jesterTOV.logging_config import get_logger

logger = get_logger("jester")


class MockMassRadiusLikelihood(LikelihoodBase):
    r"""Likelihood for a synthetic bivariate Gaussian mass-radius measurement.

    The "observation" is a 2-D Gaussian centred on *(mean_mass, mean_radius)*
    with standard deviations *std_mass* and *std_radius* and Pearson correlation
    *correlation*.  The log-likelihood for a model M-R curve is estimated by
    Monte-Carlo integration: masses are pre-sampled from the joint distribution
    at initialisation via
    :class:`~jesterTOV.inference.base.prior.MultivariateGaussianPrior`, the EOS
    is used to interpolate the predicted radius at each sampled mass, and the
    bivariate normal log-pdf is evaluated and averaged.

    The covariance matrix is built from the given standard deviations and
    correlation as

    .. math::

        \Sigma = \begin{pmatrix}
            \sigma_M^2 & \rho\,\sigma_M\sigma_R \\
            \rho\,\sigma_M\sigma_R & \sigma_R^2
        \end{pmatrix}

    Parameters
    ----------
    psr_name : str
        Identifier for this measurement (e.g., ``"PSR0"``).  Used only for
        logging and bookkeeping.
    mean_mass : float
        Mean of the observed mass distribution (:math:`M_\odot`).
    mean_radius : float
        Mean of the observed radius distribution (km).
    std_mass : float
        Standard deviation of the mass measurement (:math:`M_\odot`).
    std_radius : float
        Standard deviation of the radius measurement (km).
    correlation : float
        Pearson correlation coefficient between mass and radius,
        :math:`\rho \in (-1, 1)`.
    penalty_value : float, optional
        Log-likelihood penalty applied when the pre-sampled mass exceeds
        :math:`M_\mathrm{TOV}` (default: ``0.0``, i.e. no penalty).
    N_masses_evaluation : int, optional
        Number of (mass, radius) samples drawn at initialisation for
        Monte-Carlo integration (default: ``100``).
    N_masses_batch_size : int, optional
        Batch size passed to :func:`jax.lax.map` for memory-efficient
        processing of the mass samples (default: ``20``).
    seed : int, optional
        Random seed used for the deterministic mass pre-sampling
        (default: ``42``).
    """

    psr_name: str
    penalty_value: float
    N_masses_evaluation: int
    N_masses_batch_size: int
    seed: int
    distribution: MultivariateGaussianPrior
    fixed_mass_samples: Float[Array, " n_samples"]

    def __init__(
        self,
        psr_name: str,
        mean_mass: float,
        mean_radius: float,
        std_mass: float,
        std_radius: float,
        correlation: float,
        penalty_value: float = 0.0,
        N_masses_evaluation: int = 100,
        N_masses_batch_size: int = 20,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.psr_name = psr_name
        self.penalty_value = penalty_value
        self.N_masses_evaluation = N_masses_evaluation
        self.N_masses_batch_size = N_masses_batch_size
        self.seed = seed

        if not -1.0 < correlation < 1.0:
            raise ValueError(
                f"Correlation for {psr_name} must be strictly between -1 and 1, "
                f"got {correlation}."
            )

        # Build covariance matrix from standard deviations and correlation
        cov = jnp.array(
            [
                [std_mass**2, correlation * std_mass * std_radius],
                [correlation * std_mass * std_radius, std_radius**2],
            ]
        )
        mean = jnp.array([mean_mass, mean_radius])

        self.distribution = MultivariateGaussianPrior(
            parameter_names=["mass", "radius"],
            mean=mean,
            cov=cov,
        )

        # Pre-sample (mass, radius) pairs from the joint distribution once at
        # initialisation so that each likelihood evaluation is deterministic.
        logger.info(
            f"Pre-sampling {N_masses_evaluation} masses with seed={seed} "
            f"for mock observation '{psr_name}'"
        )
        key = jax.random.key(seed)
        samples = self.distribution.sample(key, N_masses_evaluation)
        # Keep only the mass component; radius comes from the EOS during evaluation
        self.fixed_mass_samples = samples["mass"]
        logger.info(
            f"Mock '{psr_name}' mass sample range: "
            f"[{float(jnp.min(self.fixed_mass_samples)):.3f}, "
            f"{float(jnp.max(self.fixed_mass_samples)):.3f}] Msun"
        )

    def evaluate(self, params: dict[str, Float | Array]) -> Float:
        r"""Evaluate the log likelihood for given EOS parameters.

        For each pre-sampled mass the corresponding radius is obtained by
        linear interpolation of the EOS M-R curve.  The bivariate normal
        log-pdf is computed via
        :meth:`~jesterTOV.inference.base.prior.MultivariateGaussianPrior.log_prob`
        and the Monte-Carlo average is taken via the log-sum-exp trick.

        Parameters
        ----------
        params : dict
            Must contain:

            - ``'masses_EOS'``: 1-D array of neutron star masses (:math:`M_\odot`)
              from the EOS M-R relation, sorted in ascending order.
            - ``'radii_EOS'``: 1-D array of corresponding radii (km).

        Returns
        -------
        Float
            Log likelihood :math:`\ln \mathcal{L}`.
        """
        masses_EOS: Float[Array, " n_points"] = params["masses_EOS"]
        radii_EOS: Float[Array, " n_points"] = params["radii_EOS"]
        mtov: Float = jnp.max(masses_EOS)

        def process_sample(mass: Float) -> Float:
            """Evaluate log-pdf at (mass, EOS-interpolated radius)."""
            radius = jnp.interp(mass, masses_EOS, radii_EOS)
            logpdf = self.distribution.log_prob({"mass": mass, "radius": radius})
            penalty = jnp.where(mass > mtov, self.penalty_value, 0.0)
            return logpdf + penalty

        logprobs = jax.lax.map(
            process_sample,
            self.fixed_mass_samples,
            batch_size=self.N_masses_batch_size,
        )

        n_samples = logprobs.shape[0]
        return logsumexp(logprobs) - jnp.log(n_samples)


class StackedMockMassRadiusLikelihood(LikelihoodBase):
    r"""Several mock mass-radius observations evaluated as one likelihood.

    Numerically equal to the sum of one
    :class:`MockMassRadiusLikelihood` per observation with the same settings
    (the same seed gives each observation the same standard-normal draws), but
    all observations are stored as stacked arrays and evaluated with a single
    ``vmap``. Under ``jit`` this compiles one copy of the per-observation code
    instead of one per observation, which matters for catalogs of tens to
    hundreds of mock observations.

    It also exposes the per-event interface used by the data-tempering sampler
    (``smc-pp``, :class:`~jesterTOV.inference.samplers.blackjax.smc.ibis.BlackJAXIBISSampler`):
    :attr:`event_names`, :meth:`evaluate_per_event`,
    :meth:`evaluate_single_event` and :meth:`subset`.

    Parameters
    ----------
    observations : list[dict]
        One dict per observation with keys ``name``, ``mean_mass``,
        ``mean_radius``, ``std_mass``, ``std_radius`` and ``correlation``
        (the format of the ``mock_mr`` JSON file).
    penalty_value : float, optional
        Log-likelihood penalty for a pre-sampled mass above
        :math:`M_\mathrm{TOV}` (default: ``0.0``).
    N_masses_evaluation : int, optional
        Number of masses pre-sampled per observation (default: ``100``).
    seed : int, optional
        Seed of the mass pre-sampling (default: ``42``).
    data_as_arguments : bool, optional
        Pass the observations and pre-sampled masses to the compiled programs as arguments instead of
        compiling them in as constants (default: ``False``). The program then does not depend on the data
        values, so a catalogue with the same number of observations reuses it (from the persistent
        compilation cache) instead of compiling again. The values are the same either way.
    """

    event_names: list[str]
    penalty_value: float
    N_masses_evaluation: int
    seed: int
    data_as_arguments: bool

    # Attribute names of the arrays returned by data_arrays(), by key
    _DATA_ATTRIBUTES = {
        "mean_mass": "_mean_mass",
        "mean_radius": "_mean_radius",
        "std_mass": "_std_mass",
        "std_radius": "_std_radius",
        "rho": "_rho",
        "mass_samples": "_mass_samples",
    }

    def __init__(
        self,
        observations: list[dict],
        penalty_value: float = 0.0,
        N_masses_evaluation: int = 100,
        seed: int = 42,
        data_as_arguments: bool = False,
    ) -> None:
        super().__init__()
        self.data_as_arguments = data_as_arguments
        if len(observations) == 0:
            raise ValueError(
                "StackedMockMassRadiusLikelihood needs at least one observation"
            )
        for obs in observations:
            if not -1.0 < float(obs["correlation"]) < 1.0:
                raise ValueError(
                    f"Correlation for {obs['name']} must be strictly between -1 and 1, "
                    f"got {obs['correlation']}."
                )
        self.event_names = [str(obs["name"]) for obs in observations]
        self.penalty_value = penalty_value
        self.N_masses_evaluation = N_masses_evaluation
        self.seed = seed

        mean_mass = jnp.array([float(o["mean_mass"]) for o in observations])
        mean_radius = jnp.array([float(o["mean_radius"]) for o in observations])
        std_mass = jnp.array([float(o["std_mass"]) for o in observations])
        std_radius = jnp.array([float(o["std_radius"]) for o in observations])
        rho = jnp.array([float(o["correlation"]) for o in observations])
        self._mean_mass = mean_mass
        self._mean_radius = mean_radius
        self._std_mass = std_mass
        self._std_radius = std_radius
        self._rho = rho

        # Same draws as MockMassRadiusLikelihood: x = mu + L z with z ~ N(0, 1) from key(seed);
        # the mass is the first component, so mass = mean_mass + std_mass * z[:, 0].
        z = jax.random.normal(jax.random.key(seed), shape=(N_masses_evaluation, 2))
        self._mass_samples: Float[Array, "n_events n_samples"] = (
            mean_mass[:, None] + std_mass[:, None] * z[None, :, 0]
        )
        logger.info(
            f"Pre-sampled {N_masses_evaluation} masses for each of "
            f"{len(observations)} mock mass-radius observations (seed={seed})"
        )

    @classmethod
    def _from_arrays(
        cls,
        parent: "StackedMockMassRadiusLikelihood",
        indices: Array,
        event_names: list[str],
    ) -> "StackedMockMassRadiusLikelihood":
        new = object.__new__(cls)
        new.event_names = event_names
        new.penalty_value = parent.penalty_value
        new.N_masses_evaluation = parent.N_masses_evaluation
        new.seed = parent.seed
        new.data_as_arguments = parent.data_as_arguments
        new._mean_mass = parent._mean_mass[indices]
        new._mean_radius = parent._mean_radius[indices]
        new._std_mass = parent._std_mass[indices]
        new._std_radius = parent._std_radius[indices]
        new._rho = parent._rho[indices]
        new._mass_samples = parent._mass_samples[indices]
        return new

    def data_arrays(self) -> dict[str, Array]:
        """The observations and pre-sampled masses, if ``data_as_arguments``; otherwise none."""
        if not self.data_as_arguments:
            return {}
        return {key: getattr(self, attr) for key, attr in self._DATA_ATTRIBUTES.items()}

    @contextmanager
    def bind_data(self, data: dict[str, Array]) -> Iterator[None]:
        """Use ``data`` (keys of :meth:`data_arrays`) as the observations inside the block."""
        if not data:
            yield
            return
        saved = {attr: getattr(self, attr) for attr in self._DATA_ATTRIBUTES.values()}
        try:
            for key, attr in self._DATA_ATTRIBUTES.items():
                setattr(self, attr, data[key])
            yield
        finally:
            for attr, value in saved.items():
                setattr(self, attr, value)

    @staticmethod
    def _event_loglik(
        masses: Float[Array, " n_samples"],
        mean_mass: Float,
        mean_radius: Float,
        std_mass: Float,
        std_radius: Float,
        rho: Float,
        masses_EOS: Float[Array, " n_points"],
        radii_EOS: Float[Array, " n_points"],
        penalty_value: float,
    ) -> Float:
        """Monte-Carlo log likelihood of one observation."""
        radii = jnp.interp(masses, masses_EOS, radii_EOS)
        dm = (masses - mean_mass) / std_mass
        dr = (radii - mean_radius) / std_radius
        one_minus_rho2 = 1.0 - rho**2
        logpdf = (
            -0.5 * (dm**2 - 2.0 * rho * dm * dr + dr**2) / one_minus_rho2
            - jnp.log(2.0 * jnp.pi * std_mass * std_radius)
            - 0.5 * jnp.log(one_minus_rho2)
        )
        penalty = jnp.where(masses > jnp.max(masses_EOS), penalty_value, 0.0)
        return logsumexp(logpdf + penalty) - jnp.log(masses.shape[0])

    def evaluate_per_event(
        self, params: dict[str, Float | Array]
    ) -> Float[Array, " n_events"]:
        """Log likelihood of each observation, in :attr:`event_names` order.

        Parameters
        ----------
        params : dict
            Must contain ``'masses_EOS'`` (:math:`M_\\odot`, ascending) and
            ``'radii_EOS'`` (km).

        Returns
        -------
        Array
            Shape ``(n_events,)``.
        """
        masses_EOS = params["masses_EOS"]
        radii_EOS = params["radii_EOS"]
        return jax.vmap(
            lambda m, mm, mr, sm, sr, r: self._event_loglik(
                m, mm, mr, sm, sr, r, masses_EOS, radii_EOS, self.penalty_value  # type: ignore[arg-type]
            )
        )(
            self._mass_samples,
            self._mean_mass,
            self._mean_radius,
            self._std_mass,
            self._std_radius,
            self._rho,
        )

    def evaluate_single_event(
        self, params: dict[str, Float | Array], event_index: int | Array
    ) -> Float:
        """Log likelihood of one observation, selected by a (possibly traced) index."""
        i = event_index
        return self._event_loglik(
            self._mass_samples[i],
            self._mean_mass[i],
            self._mean_radius[i],
            self._std_mass[i],
            self._std_radius[i],
            self._rho[i],
            params["masses_EOS"],  # type: ignore[arg-type]
            params["radii_EOS"],  # type: ignore[arg-type]
            self.penalty_value,
        )

    def subset(self, event_names: list[str]) -> "StackedMockMassRadiusLikelihood":
        """A likelihood over only ``event_names`` (in that order), sharing the pre-sampled masses.

        Raises
        ------
        ValueError
            If ``event_names`` is empty or contains a name not in :attr:`event_names`.
        """
        if len(event_names) == 0:
            raise ValueError("subset() requires at least one event name")
        name_to_idx = {name: i for i, name in enumerate(self.event_names)}
        unknown = [name for name in event_names if name not in name_to_idx]
        if unknown:
            raise ValueError(f"subset(): unknown event name(s): {unknown}")
        indices = jnp.array([name_to_idx[name] for name in event_names])
        return self._from_arrays(self, indices, list(event_names))

    def evaluate(self, params: dict[str, Float | Array]) -> Float:
        """Summed log likelihood over all observations."""
        return jnp.sum(self.evaluate_per_event(params))
