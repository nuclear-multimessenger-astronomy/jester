.. _likelihood-rex:

Symmetry energy from atomic nuclei
==================================

A large part of the uncertainty in the EOS around saturation density comes from the poorly known behavior of nuclear matter at large isospin asymmetry, which is captured by the symmetry energy :math:`E_{\rm{sym}}` and its slope :math:`L_{\rm{sym}}` (see the :ref:`metamodel <eos-metamodel>` page).
In particular, :math:`L_{\rm{sym}}` sets the pressure of pure neutron matter at saturation, :math:`p_{\rm{PNM}}(n_{\rm{sat}}) = \tfrac13 n_{\rm{sat}} L_{\rm{sym}}`.
Experiments on atomic nuclei probe these parameters through the neutron-skin thickness :math:`R_{\rm{skin}} = R_n - R_p`, i.e., the difference between the point neutron and proton radii of a nucleus, which correlates strongly with :math:`L_{\rm{sym}}` across nuclear energy density functionals (EDFs).
``jester`` implements the three measurements used by Koehn et al. :cite:`Koehn:2024set`, which we describe below.

Measurements
------------

*PREX-II* --- The PREX-II experiment measured the parity-violating asymmetry of electrons scattered off :math:`^{208}`\ Pb, which is sensitive to the weak form factor and hence to the neutron distribution.
Since the proton radius is known accurately from electron scattering, this yields a neutron-skin thickness of :math:`R_{\rm{skin}}^{208} = (0.283 \pm 0.071)` fm :cite:`PREX:2021umo`.

*CREX* --- The CREX experiment applied the same technique to :math:`^{48}`\ Ca, finding :math:`R_{\rm{skin}}^{48} = (0.121 \pm 0.026_{\rm{exp}} \pm 0.024_{\rm{model}})` fm :cite:`CREX:2022kgg`.
The small skin of CREX favors a lower :math:`L_{\rm{sym}}` than PREX-II, and it has been debated whether the two measurements are in tension.

*Dipole polarizability* --- The electric dipole polarizability :math:`\alpha_D` measures how strongly the protons and neutrons of a nucleus are displaced against each other by an external electric field, and is therefore sensitive to the symmetry energy.
It was measured for :math:`^{208}`\ Pb through inelastic proton scattering at forward angles :cite:`Tamii:2011pv`, giving :math:`\alpha_D = (20.1 \pm 0.6)\,{\rm{fm}}^3`.

From measurement to likelihood
------------------------------

Koehn et al. :cite:`Koehn:2024set` first inferred a posterior on :math:`(E_{\rm{sym}}, L_{\rm{sym}})` from each measurement, following the approach of Ref. :cite:`Reed:2021nqk`.
For the neutron skins, a linear fit to the predictions of a set of relativistic and non-relativistic EDFs relates :math:`R_{\rm{skin}}` to :math:`L_{\rm{sym}}`,

.. math::
    :label: rskin_fits

    R_{\rm{skin}}^{208}(L_{\rm{sym}}) = 1.69 \times 10^{-3}\,L_{\rm{sym}} + 0.09\,{\rm{fm}} \, , \qquad
    R_{\rm{skin}}^{48}(L_{\rm{sym}}) = 8.90 \times 10^{-4}\,L_{\rm{sym}} + 0.13\,{\rm{fm}} \, ,

with :math:`L_{\rm{sym}}` in MeV.
For the dipole polarizability, the EDF relation :math:`\alpha_D E_{\rm{sym}} = 493.5\,{\rm{fm}}^3\,{\rm{MeV}} + 3.08\,{\rm{fm}}^3\,L_{\rm{sym}}` of Ref. :cite:`Essick:2021ezp` (their Eq. (25)) is used, with a Gaussian error of :math:`27.6\,{\rm{fm}}^3\,{\rm{MeV}}`.
Note that Eq. (14) of Ref. :cite:`Koehn:2024set` quotes an offset of :math:`93.5\,{\rm{fm}}^3\,{\rm{MeV}}`, which is a typo, as it would give :math:`E_{\rm{sym}} \approx 12` MeV for the measured :math:`\alpha_D`.
The Gaussian likelihood of the measurement is supplemented by a term that encodes the correlation between :math:`E_{\rm{sym}}` and :math:`L_{\rm{sym}}` in the same EDF set (see Sec. III C of Ref. :cite:`Koehn:2024set`), and the parameters are sampled with uniform priors :math:`E_{\rm{sym}} \in [25, 45]` MeV and :math:`L_{\rm{sym}} \in [0, 200]` MeV.
The resulting posteriors are shown below.

.. plot:: overview/likelihoods/rex_plot.py

   Posteriors on the symmetry energy :math:`E_{\rm{sym}}` and its slope :math:`L_{\rm{sym}}` from PREX-II (blue), CREX (red), and the :math:`^{208}`\ Pb dipole polarizability (orange), as tabulated in ``jester``.
   The dark (light) regions denote the :math:`68\%` (:math:`95\%`) credible areas.

Since :math:`E_{\rm{sym}}` and :math:`L_{\rm{sym}}` are parameters of the metamodel, the posterior directly acts as the likelihood of an EOS,

.. math::
    :label: rex_likelihood

    \mathcal{L}({\rm{EOS}} | {\rm{PREX}}) = P(E_{\rm{sym}}, L_{\rm{sym}} | {\rm{PREX}}) \, ,

and analogously for CREX and the dipole polarizability.
Note that this likelihood therefore requires an EOS parametrization with :math:`E_{\rm{sym}}` and :math:`L_{\rm{sym}}` as parameters, and ``jester`` raises an error if they are not part of the prior.

Implementation in ``jester``
----------------------------

The likelihood is implemented in :class:`~jesterTOV.inference.likelihoods.rex.REXLikelihood`.
For each measurement, the logarithm of a KDE of the posterior samples of Koehn et al. is tabulated on a :math:`401 \times 401` grid covering the prior ranges above, and stored in ``jesterTOV/inference/data/koehn2024/rex_<experiment>.npz``.
At run time, the log density is interpolated bilinearly with :class:`~jesterTOV.inference.likelihoods.rex.TabulatedPosterior2D`, and values outside the grid are clamped to the nearest edge.
Compared to evaluating a KDE directly, this makes the evaluation cost independent of the number of posterior samples.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "rex"
       enabled: true
       experiment_name: "PREX"  # "PREX", "CREX" or "dipole"

To combine several measurements, add one entry per experiment.

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.rex.REXLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.REXLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
