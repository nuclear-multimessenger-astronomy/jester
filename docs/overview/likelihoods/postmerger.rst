.. _likelihood-postmerger:

Postmerger constraint from GW170817
===================================

The fate of the remnant of GW170817 constrains the EOS in a way that complements the tidal deformabilities measured during the inspiral.
Several arguments, such as the launch of a relativistic jet and the lack of a large spin-down luminosity, indicate that the remnant eventually collapsed to a black hole.
At the same time, the blue component of the kilonova AT2017gfo suggests that the collapse was not immediate, and that a rapidly rotating neutron star survived for a short time.
For the remnant to collapse, its mass must have exceeded the maximum mass that the EOS can support, which gives an upper limit on the TOV mass :cite:`Annala:2021gom,Ai:2023ykc`.
``jester`` implements this constraint as used by Koehn et al. :cite:`Koehn:2024set`, who combined the approaches of Refs. :cite:`Annala:2021gom,Ai:2023ykc`.

Likelihood
----------

Gravitational mass is not conserved during the merger, since part of it is radiated away in gravitational waves.
The mass balance is therefore set up in terms of baryonic masses, denoted by a subscript :math:`b`,

.. math::
    :label: remnant_mass

    M_{{\rm{rem}},b} = M_{1,b} + M_{2,b} - M_{\rm{ej,dyn}} - M_{\rm{disk}} \, ,

where the dynamical ejecta and disk masses are already baryonic.
The gravitational masses :math:`M_1, M_2` and the ejecta and disk masses are taken from the joint inference of GW170817, AT2017gfo, and the afterglow of GRB170817A of Ref. :cite:`Koehn:2024set`, and the EOS converts the gravitational masses of the two stars into baryonic masses.
For a given posterior sample of the binary, the likelihood is

.. math::
    :label: collapse_likelihood

    \mathcal{L}({\rm{EOS}} | {\rm{collapse}}) =
    \begin{cases}
    1 & \text{if } M_{{\rm{rem}},b} > M_{{\rm{coll}},b} \, , \\
    0 & \text{else} \, ,
    \end{cases}

where :math:`M_{{\rm{coll}},b}` is the baryonic threshold mass for collapse predicted by the EOS.

There are two natural choices for the threshold.
The baryonic TOV mass :math:`M_{{\rm{TOV}},b}` is the conservative choice, since it holds even if the remnant was a supramassive star, i.e., a rigidly rotating star above the TOV mass.
The baryonic Kepler mass :math:`M_{{\rm{Kep}},b}`, i.e., the maximum mass of a star rotating rigidly at its mass-shedding limit, is appropriate if the remnant was a hypermassive star supported by differential rotation, which is favored by the multi-messenger observations of GW170817.
Koehn et al. found :math:`M_{\rm{TOV}} = 2.20^{+0.19}_{-0.16}\,M_\odot` for the former and :math:`M_{\rm{TOV}} = 2.04^{+0.06}_{-0.06}\,M_\odot` for the latter, and used the TOV threshold as their default.

Implementation in ``jester``
----------------------------

The likelihood is implemented in :class:`~jesterTOV.inference.likelihoods.postmerger.PostmergerLikelihood`.
The baryonic masses require an additional variable in the TOV equations, namely

.. math::
    :label: baryonic_mass_ode

    \frac{{\rm{d}}M_b}{{\rm{d}}r} = \frac{4 \pi r^2 m_B n(r)}{\sqrt{1 - 2 G m(r) / (r c^2)}} \, ,

where :math:`m_B` is the baryon mass and :math:`n(r)` the baryon number density.
The likelihood therefore integrates the TOV equations once more for all central pressures of the mass-radius family, with the same scheme as the :class:`~jesterTOV.tov.gr.GRTOVSolver`, such that the gravitational and baryonic masses are consistent.
This makes the likelihood more expensive than most other likelihoods in ``jester``.

Instead of sampling the binary parameters together with the EOS, as in Ref. :cite:`Koehn:2024set`, the binary is marginalized over the :math:`7507` posterior samples of the joint inference, which are stored in ``jesterTOV/inference/data/koehn2024/postmerger_gw170817.npz``.
The likelihood of an EOS is then the fraction of samples for which the remnant exceeds the threshold, and samples with a component heavier than the TOV mass contribute zero.
Note that these samples were obtained with the EOS set of Koehn et al., and are used here independently of the EOS that is evaluated.

The two thresholds are implemented as follows.
For the TOV threshold, the step function of Eq. :eq:`collapse_likelihood` is smoothed over a width of :math:`2 \times 10^{-4}\,M_\odot`.
For the Kepler threshold, Koehn et al. computed :math:`M_{{\rm{Kep}},b}` with the ``RNS`` code :cite:`Stergioulas:1994ea`, which cannot be run inside a sampler.
Instead, ``jester`` uses the fit of Eq. (27) of Ref. :cite:`Koehn:2024set`,

.. math::
    :label: kepler_fit

    M_{{\rm{Kep}},b} = 1.737\,M_{\rm{TOV}} - 0.698\,M_\odot \, ,

with a Gaussian error of :math:`0.06\,M_\odot`, such that the step function becomes the cumulative distribution function of this Gaussian.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "postmerger"
       enabled: true
       threshold: "tov"  # "tov" or "kepler"

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.postmerger.PostmergerLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.PostmergerLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
