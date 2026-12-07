``jesterTOV.inference.samplers.blackjax.smc`` module
=====================================================

.. currentmodule:: jesterTOV.inference.samplers.blackjax.smc


Sequential Monte Carlo samplers with adaptive tempering.

SMC Samplers
------------

.. autosummary::
   :toctree: _autosummary

   base.BlackjaxSMCSampler
   random_walk.BlackJAXSMCRandomWalkSampler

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
