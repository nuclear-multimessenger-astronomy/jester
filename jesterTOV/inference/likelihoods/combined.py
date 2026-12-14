r"""Combined and utility likelihood classes"""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

import jax.numpy as jnp
from jaxtyping import Array, Float

from jesterTOV.inference.base import LikelihoodBase


class CombinedLikelihood(LikelihoodBase):
    """
    Combine multiple likelihoods into a single log-likelihood sum

    Parameters
    ----------
    likelihoods_list : list[LikelihoodBase]
        List of likelihood objects to combine

    Attributes
    ----------
    likelihoods_list : list[LikelihoodBase]
        Stored list of likelihoods
    counter : int
        Evaluation counter (for debugging/monitoring)
    """

    likelihoods_list: list[LikelihoodBase]
    counter: int

    def __init__(self, likelihoods_list: list[LikelihoodBase]) -> None:
        super().__init__()
        self.likelihoods_list = likelihoods_list
        self.counter = 0

    def evaluate(self, params: dict[str, Float | Array]) -> Float:
        """
        Evaluate combined log-likelihood

        Parameters
        ----------
        params : dict[str, Float | Array]
            Parameter dictionary passed to all likelihoods

        Returns
        -------
        Float
            Sum of all log-likelihoods
        """

        # TODO: perhaps this can be improved performance wise, with vmap or pytree?
        all_log_likelihoods: Float[Array, " n_likelihoods"] = jnp.array(
            [likelihood.evaluate(params) for likelihood in self.likelihoods_list]
        )
        return jnp.sum(all_log_likelihoods)

    def data_arrays(self) -> dict[str, Array]:
        """Data arrays of all members, keyed ``"<index>/<name>"``."""
        return {
            f"{i}/{name}": value
            for i, likelihood in enumerate(self.likelihoods_list)
            for name, value in likelihood.data_arrays().items()
        }

    @contextmanager
    def bind_data(self, data: dict[str, Array]) -> Iterator[None]:
        """Bind each member's part of ``data`` (keys as in :meth:`data_arrays`)."""
        with ExitStack() as stack:
            for i, likelihood in enumerate(self.likelihoods_list):
                prefix = f"{i}/"
                part = {
                    key[len(prefix) :]: value
                    for key, value in data.items()
                    if key.startswith(prefix)
                }
                if part:
                    stack.enter_context(likelihood.bind_data(part))
            yield


class ZeroLikelihood(LikelihoodBase):
    """
    Placeholder likelihood that always returns 0 (for testing/debugging)

    Attributes
    ----------
    counter : int
        Evaluation counter (for debugging/monitoring)
    """

    counter: int

    def __init__(self) -> None:
        super().__init__()
        self.counter = 0

    def evaluate(self, params: dict[str, Float | Array]) -> Float:
        """
        Evaluate zero log-likelihood

        Parameters
        ----------
        params : dict[str, Float | Array]
            Parameter dictionary (ignored)

        Returns
        -------
        Float
            Always returns 0.0
        """
        return 0.0
