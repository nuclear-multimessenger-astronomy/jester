``jesterTOV.inference.samplers.blackjax.smc`` module
=====================================================

.. currentmodule:: jesterTOV.inference.samplers.blackjax.smc


Sequential Monte Carlo samplers with adaptive tempering.

SMC Samplers
------------

.. autosummary::
   :toctree: _autosummary

   base.BlackjaxSMCSampler
   base.TemperingResult
   random_walk.BlackJAXSMCRandomWalkSampler

Data tempering (``smc-pp``)
---------------------------

SMC that adds the events of one likelihood one at a time and runs likelihood tempering only when a batch of new events
is informative enough (see :doc:`/overview/samplers/data_tempering`).

.. autosummary::
   :toctree: _autosummary

   ibis.BlackJAXIBISSampler
   ibis.split_event_and_background_likelihoods
   rejuvenation.rejuvenate_particles

Independence moves
------------------

Optional moves of SMC-RW (``independence_probability > 0``) that draw from a multivariate Student-t fitted to the
particles in logit coordinates of the prior box.

.. autosummary::
   :toctree: _autosummary

   independence.BoxLogit
   independence.fit_proposal
   independence.sample_student_t
   independence.student_t_log_density
