.. _sampler-data-tempering:

Data tempering (``smc-pp``)
===========================

.. note::

   This sampler was introduced in :cite:`Wouters:2026nbh`. If you use it, please cite that paper together with the
   ``jester`` methods paper, see :doc:`/citing`.

Likelihood tempering (:doc:`smc`) always starts from the prior and anneals in the full likelihood. When observations
arrive one after another, for example binary neutron star mergers detected by a next-generation gravitational-wave
observatory, this means that every new event requires a new run from scratch. Data tempering uses a different path
of intermediate distributions: the partial posteriors

.. math::

   \mathcal{P}_n(\theta) = \frac{\pi(\theta) \prod_{i=1}^{n} \mathcal{L}_i(\theta)}{\mathcal{Z}_n} ,

where :math:`\mathcal{L}_i` is the likelihood of the :math:`i`-th observation. Going from :math:`\mathcal{P}_n` to
:math:`\mathcal{P}_{n+1}` adds one observation, so a posterior that has already been computed can be updated with new
data instead of being recomputed. This idea is known as iterated batch importance sampling
:cite:`chopin2002sequential` (see also :cite:`chopin2020introduction,dai2022invitation`).

How it works
------------

Adding one observation at a time has two problems. An informative observation can change the posterior so much that
reweighting the particles with its likelihood leaves only a few effective samples. An uninformative one barely
changes the posterior, so moving all particles for it wastes time. ``smc-pp`` therefore combines data tempering with
likelihood tempering, following :cite:`Wouters:2026nbh`.

The particles always represent the partial posterior :math:`\mathcal{P}_n` given the first :math:`n` events. A new
event :math:`n+1` is first only used to reweight the particles, :math:`w^i \propto \mathcal{L}_{n+1}(\theta^i)`,
and the next events multiply these weights further. As long as the effective sample size of the weighted particles
stays above :math:`\tilde{\alpha} N` (``ess_threshold``, with :math:`N` the number of particles), the events are only
put in a queue. Once the ESS drops below the threshold after :math:`q` queued events, or when the last event is
reached, the posterior is updated: SMC with likelihood tempering runs from the current particles, treating
:math:`\mathcal{P}_n` as the prior and the product of the :math:`q` queued likelihoods as the likelihood,

.. math::

   \mathcal{P}_{n+q}(\theta) = \frac{\mathcal{Z}_n}{\mathcal{Z}_{n+q}} \, \mathcal{P}_n(\theta)
   \prod_{i=n+1}^{n+q} \mathcal{L}_i(\theta) .

The evidence of this update, multiplied with :math:`\mathcal{Z}_n`, gives :math:`\mathcal{Z}_{n+q}`. The queue is
then cleared and the next event is considered. Early on, when the posterior is still broad, updates happen after a
few events. Later on, hundreds of events can be queued before the next update.

In ``jester``, the likelihoods of a run are split in two. One likelihood provides the events: a ``gw`` block (all
events in one block, see :doc:`../likelihoods/gw`) or a ``mock_mr`` block (see :doc:`../likelihoods/mock_mr`). All
other likelihoods (radio timing, chiEFT, NICER, ...) form the starting point: ``smc-pp`` first runs ordinary SMC-RW on
the prior times these likelihoods, and only then adds the events in the order in which they appear in the
configuration. After the last update, ``n_final_rejuvenation_steps`` MCMC steps on the final posterior remove the
duplicate particles that resampling leaves behind.

Each reweighting step evaluates one event for all particles, at a cost that does not depend on the size of the
catalog. Likewise, the likelihood-tempering updates only evaluate the events added so far. In
:cite:`Wouters:2026nbh`, this processed a simulated month of about 1500 binary neutron star mergers observed by the
Einstein Telescope in under two hours on one GPU.

Configuration
-------------

The settings of the initial SMC-RW run and of every update are given under ``inner``, with the same fields as
``smc-rw``; ``inner.n_particles`` sets the number of particles.

.. code-block:: yaml

   sampler:
     type: smc-pp
     add_events: one_by_one           # or all_at_once: one tempering run with all events
     warm_start_from: null            # or the results.h5 of a run on the other likelihoods
     ess_threshold: 0.5               # update once the ESS of the reweighted particles drops below 50%
     n_final_rejuvenation_steps: 10   # MCMC steps on the final posterior
     particle_batch_size: 1000        # particles per batch when one event is evaluated
     save_intermediate_results: true  # posterior after every update in outdir/substep_results/
     inner:                           # SMC-RW settings of the initial run and of the updates
       n_particles: 5000
       n_mcmc_steps: 10
       target_ess: 0.9
       random_walk_sigma: 0.05
     output_dir: ./outdir/

``ess_threshold`` (:math:`\tilde{\alpha}`) is not ``inner.target_ess``: the former decides when an update is run,
the latter sets the temperature steps within an update. A higher ``ess_threshold`` updates more often, which costs
more time but keeps the particles more diverse.
``add_events`` chooses how the events are added. The default, ``one_by_one``, is the algorithm
described above. With ``all_at_once``, no event is reweighted: all events are added in one
likelihood-tempering run that starts from the posterior of the other likelihoods. This is useful to
update an existing posterior with a whole catalog at once.

With ``warm_start_from: <path>/results.h5``, the first SMC run on the other likelihoods is skipped: the particles
are resampled from the posterior of a previous run and the evidence starts from that run's log evidence. The
previous run can come from any sampler, but it must not contain the event likelihood, and its other likelihoods and
its EOS settings must be the same as in the current run; ``smc-pp`` checks this and stops otherwise. Relative paths
are relative to the config file.

With ``save_intermediate_results: true`` (the default), the posterior after every update is saved as a full result
file, ``outdir/substep_results/results_batch_<NN>.h5``, which can be postprocessed like the final ``results.h5``.
These files show how the posterior changes as events are added, but a run cannot be resumed from them.

Examples
--------

The directory ``examples/inference/smc_data_tempering`` contains three runs with the metamodel + CSE EOS. ``radio``
constrains the EOS with the masses of two heavy radio pulsars. ``radio_mock_mr`` adds 100 mock mass-radius
observations of a fiducial EOS and samples the joint posterior with likelihood tempering (``smc-rw``).
``radio_mock_mr_pp`` uses the same likelihoods with ``smc-pp``: it starts from the radio posterior and adds all mock
observations at once (``warm_start_from`` and ``add_events: all_at_once``), and should agree with ``radio_mock_mr``.

Diagnostics
-----------

``plot_diagnostics()`` saves ``ibis_diagnostics.png`` to the output directory. Its upper panel shows the ESS after
reweighting with each event, with the threshold and the events that triggered an update; its lower panel shows the
cumulative log evidence. The result file stores the same quantities as ``cheap_reweight_ess_history``,
``batch_boundaries`` and ``cumulative_logZ_history``.

API reference
-------------

* :class:`jesterTOV.inference.samplers.blackjax.smc.ibis.BlackJAXIBISSampler`
* :class:`jesterTOV.inference.config.schema.SMCPartialPosteriorsSamplerConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
