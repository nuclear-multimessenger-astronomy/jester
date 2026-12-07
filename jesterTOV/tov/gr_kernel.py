r"""The GR TOV solver with the integration done by a compiled kernel.

:class:`GRTOVKernelSolver` gives the families of :class:`jesterTOV.tov.gr.GRTOVSolver` (the same
equations, Dopri5 and step-size controller) from the compiled kernel of :mod:`jesterTOV.tov.kernels`,
which integrates every star of a batch of families in one launch. It is selected with
``tov: {type: gr, backend: kernel}``. The kernel has no derivatives, so this solver is for samplers that
only evaluate the likelihood (e.g. SMC with random-walk moves).
"""

import jax
import jax.numpy as jnp

from jesterTOV.tov import kernels
from jesterTOV.tov.data_classes import EOSData, FamilyData, TOVSolution
from jesterTOV.tov.gr import GRTOVSolver


class GRTOVKernelSolver(GRTOVSolver):
    """GR TOV solver whose integrations run in the compiled kernel of :mod:`jesterTOV.tov.kernels`.

    Parameters
    ----------
    rtol, atol : float
        Tolerances of the step-size controller (those of :class:`GRTOVSolver` by default).
    """

    def __init__(self, rtol: float = 1e-5, atol: float = 1e-6) -> None:
        self.rtol = rtol
        self.atol = atol
        kernels.ensure_registered()

    def _tables(self, eos_data: EOSData) -> jax.Array:
        return kernels.pack_tables(
            eos_data.hs, eos_data.es, eos_data.ps, eos_data.dloge_dlogps
        )

    def solve(
        self, eos_data: EOSData, pc: float, tov_params: dict[str, float] = {}
    ) -> TOVSolution:
        """Solve the TOV equations for one central pressure (see :meth:`GRTOVSolver.solve`)."""
        M, R, k2, _ = kernels.tov_family(
            self._tables(eos_data), jnp.reshape(pc, (1,)), self.rtol, self.atol
        )
        # traced scalars, annotated as float in TOVSolution
        return TOVSolution(M=M[0], R=R[0], k2=k2[0])  # type: ignore[arg-type]

    def construct_family(
        self,
        eos_data: EOSData,
        ndat: int,
        min_nsat: float,
        tov_params: dict[str, float] = {},
    ) -> FamilyData:
        """Construct the M-R-Λ family as :meth:`GRTOVSolver.construct_family`, with all its stars in one
        call of the kernel."""
        is_valid_eos = (
            jnp.all(eos_data.ps > 0)
            & jnp.all(eos_data.hs > 0)
            & jnp.all(eos_data.es > 0)
            & jnp.all(eos_data.cs2 >= 0)
            & jnp.all(eos_data.cs2 <= 1)
        )
        eos_data = jax.tree_util.tree_map(
            lambda x: jnp.where(is_valid_eos, x, jnp.nan), eos_data
        )
        pc_min = self._get_pc_min(eos_data, min_nsat)
        pc_max = self._get_pc_max(eos_data)
        pcs = jnp.logspace(jnp.log10(pc_min), jnp.log10(pc_max), num=ndat)
        masses, radii, k2s, _ = kernels.tov_family(
            self._tables(eos_data), pcs, self.rtol, self.atol
        )
        return self._create_family_data(pcs, masses, radii, k2s, ndat)
