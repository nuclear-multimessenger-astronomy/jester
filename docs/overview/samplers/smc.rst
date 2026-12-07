.. _sampler-smc:

Sequential Monte Carlo (SMC)
=============================

SMC is the recommended default sampler for EOS inference. It anneals a particle population from the prior (:math:`\lambda = 0`) to the posterior (:math:`\lambda = 1`) through a sequence of tempered distributions :math:`\pi_\lambda(\theta) \propto p(\theta)\, \mathcal{L}(\theta)^\lambda`, with :math:`\lambda = 1/T` the so-called inverse temperature.

**How it works.** At each annealing step, the next temperature :math:`\lambda` is chosen adaptively so that the effective sample size (ESS) after importance reweighting stays at ``target_ess`` x N. Particles are resampled with systematic resampling, then refreshed by running ``n_mcmc_steps`` Gaussian random walk Metropolis-Hastings transitions. The loop terminates when :math:`\lambda = 1`.

Evidence is accumulated as :math:`\log Z = \sum_t \Delta \log Z_t`, where each increment is computed from the importance weights at step *t*.

The sampler is implemented in ``blackjax``. For more information about the inner workings, check out the ``blackjax`` source code here: https://github.com/blackjax-devs/blackjax. The ``blackjax`` SMC api is available in the documentation here: https://blackjax-devs.github.io/blackjax/autoapi/blackjax/smc/index.html.


Gaussian Random Walk kernel (``smc-rw``)
-----------------------------------------

The proposal covariance is estimated from the current particle cloud and scaled by ``random_walk_sigma``\ :sup:`2`:

.. math::

   \Sigma_\text{prop} = \sigma^2 \cdot \hat{\Sigma}_\text{particles}

The covariance shape adapts every tempering step; the overall scale is fixed unless adaptive step sizes are switched on (see below). This makes the kernel well-suited to posteriors whose shape changes significantly during annealing.

**This is the default sampler.** Runs without GW or NICER likelihoods fit on a laptop; runs with them are best done on a GPU.

.. code-block:: yaml

   sampler:
     type: smc-rw
     n_particles: 5000       # number of SMC particles
     n_mcmc_steps: 10        # number of MCMC steps per annealing level
     target_ess: 0.9         # target ESS to compute next temperature
     random_walk_sigma: 0.5  # proposal = sigma^2 * empirical covariance

Adaptive step size
------------------

With a fixed ``random_walk_sigma``, the acceptance rate can collapse when the posterior narrows quickly during annealing, as happens for high signal-to-noise observations. Setting ``adaptive_step_size: true`` gives each particle :math:`i` its own scale :math:`s_i`, with proposal covariance :math:`s_i^2 \sigma^2 \hat{\Sigma}_\text{particles}`. After every annealing step the scales are updated from the acceptance rates :math:`a_i` of that step,

.. math::

   \tilde{s}_i = s_i \exp(a_i - a_\text{target}), \qquad s_i \leftarrow \tfrac{1}{2}\left(\tilde{s}_i + \langle \tilde{s} \rangle\right),

which drives the acceptance rate towards ``target_acceptance_rate`` (default 0.234, the optimal value for random walk Metropolis in many dimensions). Before annealing starts, ``n_pretune_steps`` pilot steps on the prior calibrate the initial scales, so a poorly chosen ``random_walk_sigma`` corrects itself without any likelihood evaluations.

.. code-block:: yaml

   sampler:
     type: smc-rw
     n_particles: 5000
     n_mcmc_steps: 10
     target_ess: 0.9
     random_walk_sigma: 0.05       # starting value
     adaptive_step_size: true
     target_acceptance_rate: 0.234 # default
     n_pretune_steps: 20           # default; 0 disables pretuning

For the GW170817 and NICER examples, adaptive and fixed step sizes give the same posterior within the seed-to-seed scatter; the acceptance rate then settles near 0.19 instead of about 0.7.

Diagnostics
-----------

After sampling, ``plot_diagnostics()`` produces a three-panel figure showing the temperature schedule, ESS evolution, and acceptance rate over annealing steps. These are saved automatically to the output directory as ``smc_diagnostics.png``.

API reference
-------------

* :class:`jesterTOV.inference.samplers.blackjax.smc.random_walk.BlackJAXSMCRandomWalkSampler`
* :class:`jesterTOV.inference.samplers.blackjax.smc.base.BlackjaxSMCSampler` (base class)
