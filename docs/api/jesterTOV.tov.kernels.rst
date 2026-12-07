``jesterTOV.tov.kernels`` module
================================

.. currentmodule:: jesterTOV.tov.kernels

.. automodule:: jesterTOV.tov.kernels
   :no-members:

The GR TOV integration as a compiled C++ (CPU) and CUDA (GPU) kernel, called from JAX through the XLA FFI.
It is used by :class:`jesterTOV.tov.gr_kernel.GRTOVKernelSolver`.

Functions
---------

.. autosummary::
   :nosignatures:
   :toctree: _autosummary/

   ensure_registered
   pack_tables
   tov_family
