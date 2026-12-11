.. _overview-samplers:

Samplers
========

JESTER provides modern Bayesian sampling algorithms optimized for EOS inference with JAX acceleration. All samplers support GPU hardware and automatic differentiation.

Sequential Monte Carlo (SMC)
-----------------------------

Adaptive tempering with a Gaussian random walk kernel. Recommended default.

:doc:`samplers/smc`

Data tempering (``smc-pp``)
---------------------------

Adds the events of a growing catalog (GW events or mock mass-radius observations) one at a time to an existing
posterior, and runs likelihood tempering only when a batch of new events changes the posterior enough. Introduced in
:cite:`Wouters:2026nbh`.

:doc:`samplers/data_tempering`

Nested Sampling (NS-AW)
------------------------

Acceptance Walk variant for evidence computation and parameter estimation.

:doc:`samplers/nested_sampling`

EOS Reweighting
----------------

Evaluates jester's likelihoods on a fixed, tabulated set of EOS curves via importance sampling, rather than sampling a parametric EOS model.

:doc:`samplers/eos_reweighting`

.. toctree::
   :hidden:

   samplers/smc
   samplers/data_tempering
   samplers/nested_sampling
   samplers/eos_reweighting

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
