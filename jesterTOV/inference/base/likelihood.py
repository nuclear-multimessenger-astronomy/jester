r"""Likelihood base class for JESTER inference system.

This module contains the LikelihoodBase class, which was originally from Jim (jimgw v0.2.0).
It is copied here to remove the dependency on jimgw.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from jaxtyping import Array, Float


class LikelihoodBase(ABC):
    """
    Base class for likelihoods.

    This class is designed for likelihoods where data is encapsulated within the
    likelihood object during initialization. This differs from other frameworks
    (e.g., jimgw) that pass data at evaluation time.

    The likelihood encapsulates:
    - The data: observations or measurements (stored internally)
    - The model: theoretical predictions (computed from parameters)

    It evaluates the log-likelihood for a given set of parameters, using the
    internally stored data.
    """

    _model: Any
    _data: Any

    @property
    def model(self) -> Any:
        """
        The model for the likelihood.

        Returns
        -------
        Any
            The model object. Specific type depends on the likelihood implementation.
        """
        return self._model

    @property
    def data(self) -> Any:
        """
        The data for the likelihood.

        Returns
        -------
        Any
            The data object. Specific type depends on the likelihood implementation.
        """
        return self._data

    @abstractmethod
    def evaluate(self, params: dict[str, Float]) -> Float:
        """
        Evaluate the log-likelihood for a given set of parameters.

        Parameters
        ----------
        params : dict[str, Float]
            Dictionary of parameter names to values.

        Returns
        -------
        log_likelihood : Float
            The log-likelihood value.
        """
        raise NotImplementedError

    def data_arrays(self) -> dict[str, Array]:
        """Data arrays that compiled functions take as arguments instead of constants.

        By default a likelihood has none, and its data are compiled into the programs as constants.
        A likelihood that returns its data here (and replaces them in :meth:`bind_data`) compiles to a
        program that does not depend on the data values, so another data set of the same shapes reuses it.
        See :func:`jesterTOV.inference.samplers.jester_sampler.jit_with_likelihood_data`.

        Returns
        -------
        dict[str, Array]
            Name to array; empty by default.
        """
        return {}

    @contextmanager
    def bind_data(self, data: dict[str, Array]) -> Iterator[None]:
        """Use ``data`` (same keys as :meth:`data_arrays`) instead of the stored arrays inside the block.

        Used while tracing, with ``data`` the traced arguments of the compiled function. Does nothing by
        default.
        """
        yield
