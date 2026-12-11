``jesterTOV.tov.gr_kernel`` module
==================================

.. currentmodule:: jesterTOV.tov.gr_kernel

The GR TOV solver with its integrations done by the compiled kernel of :mod:`jesterTOV.tov.kernels`. Select it
in a configuration with ``tov: {type: gr, backend: kernel}``. The kernel has no derivatives, so this solver is
meant for samplers that only evaluate the likelihood, such as SMC with random-walk moves.

Classes
-------

.. autosummary::
   :nosignatures:
   :toctree: _autosummary/

   GRTOVKernelSolver
