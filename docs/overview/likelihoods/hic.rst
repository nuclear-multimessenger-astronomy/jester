.. _likelihood-hic:

Heavy-ion collisions
====================

In heavy-ion collision (HIC) experiments, atomic nuclei are collided at relativistic energies, such that nuclear matter is briefly compressed to densities above saturation.
For beam energies up to about :math:`2` GeV per nucleon, these experiments probe the EOS at densities of roughly :math:`1` to :math:`2\,n_{\rm{sat}}`, which complements the :ref:`chiEFT <likelihood-chieft>` constraint at lower densities.
``jester`` implements the HIC constraint used by Koehn et al. :cite:`Koehn:2024set`, which is based on the analysis of Huth et al. :cite:`Huth:2021bsp` of the ASY-EOS experiment :cite:`Russotto:2016ucm`.

From elliptic flow to pressure
------------------------------

The ASY-EOS experiment at GSI collided gold nuclei at :math:`400` MeV per nucleon.
The expansion of the hot and dense matter formed in the collision depends on the achieved compression, and is therefore sensitive to the EOS.
This is quantified by the elliptic flow, i.e., the second Fourier coefficient of the azimuthal distribution of the emitted particles with respect to the reaction plane.
Since the initial isospin asymmetry of the colliding nuclei is small, Ref. :cite:`Russotto:2016ucm` used the ratio of the elliptic flows of neutrons and charged particles, which is sensitive to the symmetry energy.
Comparing this ratio to transport-model simulations, in which the potential part of the symmetry energy scales as :math:`(n/n_{\rm{sat}})^{\gamma_{\rm{asy}}}`, gives :math:`\gamma_{\rm{asy}} = 0.68 \pm 0.19` for :math:`E_{\rm{sym}} = 31` MeV and :math:`\gamma_{\rm{asy}} = 0.72 \pm 0.19` for :math:`E_{\rm{sym}} = 34` MeV.

Huth et al. :cite:`Huth:2021bsp` translated this result into a distribution of the pressure of neutron-star matter in beta equilibrium, varying :math:`E_{\rm{sym}}` uniformly between :math:`31` and :math:`34` MeV and drawing the incompressibility :math:`K_{\rm{sat}}` from a Gaussian with mean :math:`200` MeV and standard deviation :math:`25` MeV.
This gives a distribution :math:`P(p, n | {\rm{HIC}})` of the pressure at each density :math:`n`.
However, the experiment is not equally sensitive at all densities.
The sensitivity :math:`C(n)` of the flow ratio was determined in Ref. :cite:`Russotto:2016ucm`, and peaks around saturation density.
Following Eq. (19) of Ref. :cite:`Koehn:2024set`, the likelihood of an EOS with pressure :math:`p(n)` is the pressure distribution integrated over density and weighted by the sensitivity,

.. math::
    :label: hic_likelihood

    \mathcal{L}({\rm{EOS}} | {\rm{HIC}}) = \int {\rm{d}}n \, P\big(p(n), n \,|\, {\rm{HIC}}\big) \, C(n) \, .

The figure below shows the pressure distribution and the sensitivity curve.

.. plot:: overview/likelihoods/hic_plot.py

   Pressure constraint from the ASY-EOS experiment.
   *Top panel*: median (white line) and :math:`68\%` (:math:`95\%`) credible band in dark (light) blue of the pressure in beta equilibrium.
   *Bottom panel*: sensitivity :math:`C(n)` of the experiment, normalized to its maximum.

Implementation in ``jester``
----------------------------

The likelihood is implemented in :class:`~jesterTOV.inference.likelihoods.hic.HICLikelihood`.
At each density, the pressure distribution of Ref. :cite:`Huth:2021bsp` is well described by a skew-normal distribution, with location :math:`\xi(n)`, scale :math:`\omega(n)`, and shape :math:`\alpha(n)`,

.. math::
    :label: hic_skewnormal

    P(p, n | {\rm{HIC}}) = \frac{2}{\omega} \, \phi\!\left(z\right) \Phi\!\left(\alpha z\right) \, , \qquad z = \frac{p - \xi}{\omega} \, ,

where :math:`\phi` and :math:`\Phi` are the probability density and cumulative distribution function of the standard normal distribution.
The three parameters and :math:`\log C(n)` are tabulated on a grid of :math:`300` densities between :math:`0.5` and :math:`2.5\,n_{\rm{sat}}`, stored in ``jesterTOV/inference/data/koehn2024/hic.npz``.
The integral in Eq. :eq:`hic_likelihood` is evaluated as a sum over this uniform grid, computed in log space, where the constant grid spacing is absorbed in the normalization of the likelihood.
The pressure of the EOS at the grid densities is obtained by linear interpolation of the EOS table.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "hic"
       enabled: true

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.hic.HICLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.HICLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
