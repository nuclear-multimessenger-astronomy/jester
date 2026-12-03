.. _likelihood-mr-table:

Mass-radius measurements from X-ray spectra
===========================================

Besides the :ref:`NICER <likelihood-nicer>` pulse-profile measurements, the mass and radius of a neutron star can be inferred from its thermal X-ray emission.
As for any star, the effective temperature and the luminosity determine the emitting area, and hence the radius, while the gravitational redshift and light bending give access to the mass.
In practice, these measurements are subject to larger systematic uncertainties, for instance from the distance to the source, the composition of the atmosphere, and the assumption that the full surface emits uniformly.
``jester`` provides the five such measurements analyzed by Koehn et al. :cite:`Koehn:2024set`, together with tabulated versions of the NICER posteriors they used, so that their results can be reproduced.
Below, we describe the sources, then the likelihood and its implementation.

Sources
-------

*4U 1702-429* --- Thermonuclear (type-I) X-ray bursts occur when accreted material piles up on the surface of a neutron star in a low-mass X-ray binary (LMXB) until it ignites in a runaway fusion reaction.
Since the burst emission originates from the surface, its spectrum carries information on the mass and radius.
Nättilä et al. :cite:`Nattila:2017wtj` fitted atmosphere models directly to the spectra of five bursts of 4U 1702-429, and obtained a comparatively narrow posterior with their model :math:`\mathbb{D}`, which samples additionally over the metallicity and a systematic uncertainty.
This is one of the most constraining measurements in Ref. :cite:`Koehn:2024set`, but it relies on the assumptions that the full surface emits and that the accretion environment is unaffected by the burst.

*SAX J1808.4-3658* --- Goodwin et al. :cite:`Goodwin:2019qbe` inferred the mass and radius of this burster by matching the observed burst properties to a semi-analytical ignition model.
The mass is poorly constrained, such that the measurement mostly acts as an upper limit of about :math:`15` km on the radius.

*Quiescent LMXBs* --- The accretion onto neutron stars in some LMXBs stops for months to years, during which the star mainly emits thermal radiation from its surface.
Steiner et al. :cite:`Steiner:2017vmg` analyzed eight such quiescent LMXBs (qLMXBs) in globular clusters, whose distances are known relatively well.
Following Ref. :cite:`Koehn:2024set`, we only use the stars in :math:`\omega` Centauri and X5 in 47 Tucanae, for which a hydrogen atmosphere is well motivated, which avoids the uncertainty from the atmospheric composition.

*HESS J1731-347* --- Doroshenko et al. :cite:`Doroshenko:2022nwp` fitted the X-ray spectrum of the central compact object in this supernova remnant with a carbon atmosphere, using a distance from Gaia, and found an unusually low mass and radius of about :math:`0.77\,M_\odot` and :math:`10.4` km.
This result strongly favors soft EOSs.
However, it depends heavily on the assumption of a uniformly emitting carbon atmosphere and on the distance, and should therefore be used with care.

The figure below shows the posteriors of these sources.

.. plot:: overview/likelihoods/mr_table_plot.py

   Mass-radius posteriors of the X-ray sources available in :class:`~jesterTOV.inference.likelihoods.mr_table.MRTableLikelihood`, as tabulated in ``jester``.
   The dark (light) regions denote the :math:`68\%` (:math:`95\%`) credible areas.
   The measured grid of 4U 1702-429 is smoothed for display only.

*NICER* --- The tables also include the NICER posteriors of PSR J0030+0451 (Riley et al. :cite:`Riley:2019yda` and Miller et al. :cite:`Miller:2019cac`) and PSR J0740+6620 (Salmi et al. :cite:`Salmi:2024aum` and Dittmann et al. :cite:`Dittmann:2024mbo`), as used by Koehn et al.
For new analyses, we recommend the flow-based :ref:`NICER likelihood <likelihood-nicer>` instead, which includes more recent analyses.

Likelihood
----------

As for the NICER likelihood, the likelihood of a mass-radius posterior :math:`P(M, R | d)` is obtained by integrating it along the mass-radius curve :math:`R(M)` of the EOS,

.. math::
    :label: mr_table_likelihood

    \mathcal{L}({\rm{EOS}} | d) = \frac{1}{M_{\rm{TOV}}} \int_0^{M_{\rm{TOV}}} P\big(M, R(M) \,|\, d\big) \, {\rm{d}}M \, ,

where the factor :math:`1/M_{\rm{TOV}}` corresponds to a flat prior on the mass of the star up to the TOV mass.
For two independent stars, such as the two qLMXBs, the likelihoods are multiplied, and for two analyses of the same star, such as the Amsterdam and Maryland analyses of NICER data, their arithmetic mean is taken.

Implementation in ``jester``
----------------------------

The likelihood is implemented in :class:`~jesterTOV.inference.likelihoods.mr_table.MRTableLikelihood`.
Each posterior is stored as a table on a rectilinear grid in :math:`(R, M)`, in ``jesterTOV/inference/data/koehn2024/mr_<name>.npz``.
For 4U 1702-429 and the qLMXBs, the tables are the posterior grids of the original analyses, which are interpolated linearly.
For the other sources, the tables hold the logarithm of a KDE of the posterior samples, which is interpolated in log space.
Compared to evaluating a KDE of the samples directly, the tables are small enough to be stored in the repository and their evaluation does not depend on the number of samples.

The integral in Eq. :eq:`mr_table_likelihood` is evaluated on a fixed grid of masses with a spacing of :math:`0.02\,M_\odot` (:math:`0.01\,M_\odot` for 4U 1702-429), on which only the nodes below :math:`M_{\rm{TOV}}` are counted, as in the original analysis.
The radius at each mass node is obtained by interpolating the mass-radius curve of the EOS.

The function :func:`~jesterTOV.inference.likelihoods.mr_table.load_koehn2024_mr_likelihood`, which is used by the ``mr_table`` configuration, sets up the likelihoods such that they reproduce the per-EOS likelihoods behind the published results of Ref. :cite:`Koehn:2024set`.
These differ from Eq. :eq:`mr_table_likelihood` in two ways.
First, the factor :math:`1/M_{\rm{TOV}}` is included for NICER, SAX J1808.4-3658, and HESS J1731-347, but not for 4U 1702-429 and the qLMXBs.
Second, the two qLMXB posteriors are multiplied inside a single mass integral, instead of multiplying two separate integrals.
Moreover, the NICER mixtures of the two analysis groups carry relative weights, since each analysis was normalized over the EOS set of Koehn et al. before averaging.
Other conventions can be set up by creating :class:`~jesterTOV.inference.likelihoods.mr_table.MRTableLikelihood` directly, with the ``combine``, ``weights``, and ``divide_by_mtov`` arguments.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "mr_table"
       enabled: true
       name: "4U_1702"  # "4U_1702", "SAX", "J1731", "qLMXBs", "J0030" or "J0740"

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.mr_table.MRTableLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.MRTableLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
