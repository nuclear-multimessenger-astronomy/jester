.. _likelihood-black-widow:

Black widow pulsar PSR J0952-0607
=================================

Black widow pulsars are binary pulsars whose companion is a low-mass star or brown dwarf, of which the outer layers are being evaporated by the pulsar wind.
The light curve of the companion is strongly affected by this heating and by its tidal deformation, and modeling it constrains the inclination of the binary.
Combined with the orbital period and the radial velocity of the companion, this gives the masses of both objects.
Romani et al. :cite:`Romani:2022jhd` applied this method to PSR J0952-0607, using light curves and spectra from the Keck telescope, and found a pulsar mass of :math:`M = (2.35 \pm 0.17)\,M_\odot` (:math:`68\%` credible level), which makes it one of the heaviest neutron stars known.
Koehn et al. :cite:`Koehn:2024set` included this measurement as the only black widow pulsar in their analysis, since the fit of Ref. :cite:`Romani:2022jhd` has small residuals and its result was robust against changes of the heating model.

Likelihood
----------

The likelihood of a mass measurement is similar to the one of the :ref:`radio timing <likelihood-radio>` measurements.
However, PSR J0952-0607 spins at :math:`707` Hz, the second-fastest spin of any known pulsar, and rotation allows a star to support more mass than the TOV mass.
Therefore, the integral over the measured mass extends up to :math:`M_{\rm{rot}}`, the maximum mass of a star rotating at :math:`707` Hz,

.. math::
    :label: black_widow_likelihood

    \mathcal{L}({\rm{EOS}} | {\rm{PSR\ J0952}}) = \frac{1}{M_{\rm{rot}}} \int_0^{M_{\rm{rot}}} P(M | d) \, {\rm{d}}M
    = \frac{1}{M_{\rm{rot}}} \left[ \Phi\!\left(\frac{M_{\rm{rot}} - \mu}{\sigma}\right) - \Phi\!\left(-\frac{\mu}{\sigma}\right) \right] \, ,

where :math:`\mu` and :math:`\sigma` are the mean and standard deviation of the Gaussian mass measurement, and :math:`\Phi` is the cumulative distribution function of the standard normal distribution.
Since :math:`\Phi(-\mu/\sigma)` is negligible for this measurement, it is dropped in ``jester``.

Koehn et al. computed :math:`M_{\rm{rot}}` for each EOS with the ``RNS`` code :cite:`Stergioulas:1994ea`, finding on average a value :math:`3.8\%` above the TOV mass, and up to :math:`15\%` for EOSs with a small compactness.
Since ``RNS`` cannot be run inside a sampler, ``jester`` uses the fit of Eq. (10) in Ref. :cite:`Koehn:2024set` to these values,

.. math::
    :label: mrot_fit

    M_{\rm{rot}} = \left(1 + a x + b x^2 + c x^3\right) M_{\rm{TOV}} \, , \qquad x = \frac{R_{\rm{TOV}}}{G M_{\rm{TOV}} / c^2} \, ,

with :math:`a = 0.0487`, :math:`b = -0.0203`, and :math:`c = 0.0026`, and where :math:`R_{\rm{TOV}}` is the radius of the heaviest non-rotating star.
This fit reproduces the ``RNS`` values with a scatter of about :math:`0.03\,M_\odot`.
For EOSs with :math:`M_{\rm{TOV}} < 1.5\,M_\odot`, we set :math:`M_{\rm{rot}} = 1.1\,M_{\rm{TOV}}` as in Ref. :cite:`Koehn:2024set`, although these EOSs have a negligible likelihood anyway.

.. note::

   Koehn et al. used the fit of Eq. :eq:`mrot_fit` only for the :math:`139` EOSs for which ``RNS`` failed, and the ``RNS`` values otherwise.
   Results obtained with ``jester`` can therefore differ slightly from theirs, in particular for EOSs with a small compactness, where the fit is least accurate.

Ref. :cite:`Romani:2022jhd` also reported a mass of :math:`(2.50 \pm 0.20)\,M_\odot` when including some outlying light-curve points, which may indicate an instrumental bias.
This value can be used by changing ``mass_mean`` and ``mass_std`` in the configuration.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "black_widow"
       enabled: true
       mass_mean: 2.35  # solar masses
       mass_std: 0.17   # solar masses

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.radio.BlackWidowLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.BlackWidowLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
