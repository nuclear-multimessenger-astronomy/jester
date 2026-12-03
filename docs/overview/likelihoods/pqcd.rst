.. _likelihood-pqcd:

Perturbative QCD
================

At baryon number densities of around :math:`40\,n_{\rm{sat}}`, matter is expected to consist of deconfined quarks and gluons, and its EOS can be computed from first principles in perturbative quantum chromodynamics (pQCD).
Such densities are far beyond those reached in neutron stars, but the pQCD EOS still constrains the EOS at neutron-star densities, since the two have to be connected by an EOS that is mechanically stable and causal (i.e., :math:`0 \leq c_s^2 \leq 1`) at all intermediate densities :cite:`Komoltsev:2021jzg`.
``jester`` implements the two versions of this constraint used by Koehn et al. :cite:`Koehn:2024set`, which they call pQCD and pQCD\ :math:`*`.
Below, we first explain the conservative pQCD constraint, and then its more informative extension.

Integral constraints from pQCD
------------------------------

Consider a point :math:`(\mu_L, n_L, p_L)` on a candidate EOS, with baryon chemical potential :math:`\mu_L = (\epsilon_L + p_L)/n_L`, and the pQCD EOS at a high chemical potential :math:`\mu_H`, with density :math:`n_H` and pressure :math:`p_H`.
By constructing the most extreme stable and causal interpolations between these two points, Ref. :cite:`Komoltsev:2021jzg` showed that such an interpolation only exists if

.. math::
    :label: pqcd_condition

    \Delta p_{\rm{min}} \leq p_H - p_L \leq \Delta p_{\rm{max}} \, ,

with

.. math::
    :label: pqcd_delta_p

    \Delta p_{\rm{min}} = \frac{\mu_H^2 - \mu_L^2}{2 \mu_L} n_L \, , \qquad
    \Delta p_{\rm{max}} = \frac{\mu_H^2 - \mu_L^2}{2 \mu_H} n_H \, .

Moreover, causality requires the density to grow at least linearly with the chemical potential, such that :math:`n_L / \mu_L \leq n_H / \mu_H`.
The pQCD prediction for :math:`(n_H, p_H)` carries uncertainties from the truncation of the perturbative series, which Ref. :cite:`Gorda:2023usm` quantified with the Bayesian MiHO algorithm :cite:`Duhr:2021mfd` for the missing higher orders, and by marginalizing over the dimensionless renormalization scale :math:`X = 3\bar{\Lambda}/(2\mu_H)` with a log-uniform distribution between :math:`1/2` and :math:`2`.
The likelihood of a matching point is then the probability that Eq. :eq:`pqcd_condition` holds, averaged over these uncertainties (Eq. (2.9) in Ref. :cite:`Gorda:2023usm`):

.. math::
    :label: pqcd_likelihood

    \mathcal{L}({\rm{EOS}} | {\rm{pQCD}}) = \int {\rm{d}}X \, {\rm{d}}p_H \, {\rm{d}}n_H \, \mathbb{1}\left[\Delta p_{\rm{min}} \leq p_H - p_L \leq \Delta p_{\rm{max}}\right] P_{\rm{MHO}}(p_H, n_H | X) \, P_{\rm{SM}}(X) \, ,

where :math:`\mathbb{1}` is the indicator function, and :math:`P_{\rm{SM}}(X)` weighs each scale by its marginal likelihood in the statistical model of MiHO.
Following Refs. :cite:`Gorda:2023usm,Koehn:2024set`, we use :math:`\mu_H = 2.6` GeV.

The constraint becomes more restrictive the higher the density :math:`n_L` at which the candidate EOS is matched to pQCD :cite:`Somasundaram:2022ztm,Gorda:2022jvk`.
Following Refs. :cite:`Somasundaram:2022ztm,Koehn:2024set`, we match each EOS at its TOV density :math:`n_{\rm{TOV}}`, i.e., the central density of the heaviest stable star.
In principle, the part of the EOS above :math:`n_{\rm{TOV}}` could still violate the pQCD constraint.
However, this part of the EOS is not accessible to any astrophysical or nuclear constraint, and matching at the TOV density avoids relying on the extrapolation of the EOS parametrization beyond it.

The pQCD\ :math:`*` constraint
------------------------------

Eq. :eq:`pqcd_likelihood` assigns the same likelihood to an EOS that can only be connected to pQCD through one of the most extreme interpolations, and to an EOS that allows for many plausible extensions above :math:`n_{\rm{TOV}}`.
Ref. :cite:`Komoltsev:2023zor` addressed this by generating an ensemble of high-density EOS extensions with Gaussian processes, conditioned on the pQCD speed of sound between roughly :math:`25` and :math:`40\,n_{\rm{sat}}`.
The QCD likelihood at a matching point :math:`(n_L, \epsilon_L, p_L)` is then the kernel density estimate (KDE) of this ensemble at that point.
Koehn et al. :cite:`Koehn:2024set` call this constraint pQCD\ :math:`*`.
It is more informative than the pQCD constraint, but also more model dependent, as it relies on the choice of the Gaussian process.

The figure below shows both likelihoods in the energy density-pressure plane at a matching density of :math:`5\,n_{\rm{sat}}`.
The pQCD likelihood only excludes regions that cannot be connected to pQCD at all, while pQCD\ :math:`*` concentrates the likelihood in a narrow band of chemical potentials.

.. plot:: overview/likelihoods/pqcd_plot.py

   Likelihood of a matching point :math:`(\epsilon_L, p_L)` at :math:`n_L = 5\,n_{\rm{sat}}` for the pQCD (left) and pQCD\ :math:`*` (right) constraints, each normalized to its maximum.

Implementation in ``jester``
----------------------------

Both likelihoods first locate the TOV point of the EOS.
The TOV pressure :math:`p_{\rm{TOV}}` is the central pressure of the heaviest star in the mass-radius family, and :math:`n_{\rm{TOV}}` and :math:`\epsilon_{\rm{TOV}}` are obtained by interpolating the EOS tables at that pressure.

The pQCD likelihood, :class:`~jesterTOV.inference.likelihoods.pqcd.PQCDLikelihood`, evaluates Eq. :eq:`pqcd_likelihood` as a Monte Carlo average over :math:`10^5` weighted draws of :math:`(n_H, p_H)` at :math:`\mu_H = 2.6` GeV, which were generated following Ref. :cite:`Gorda:2023usm` and include the marginalization over :math:`X`.
The draws are stored in ``jesterTOV/inference/data/koehn2024/pqcd_miho.npz``.

The pQCD\ :math:`*` likelihood, :class:`~jesterTOV.inference.likelihoods.pqcd.PQCDStarLikelihood`, uses the KDE of the conditioned ensemble from the public code of Ref. :cite:`Komoltsev:2023zor` (Zenodo record `10592568 <https://zenodo.org/records/10592568>`_).
Since a KDE over the full ensemble is too expensive to evaluate inside a sampler, we tabulate its logarithm on :math:`51` density nodes between :math:`1` and :math:`26\,n_{\rm{sat}}`.
At each node, the energy density and pressure are whitened with the mean and Cholesky factor of the covariance of the ensemble at that density, and the log density is stored on a grid of these whitened coordinates, which follows the narrow and strongly correlated shape of the ensemble.
The likelihood at an arbitrary :math:`n_{\rm{TOV}}` is obtained by bilinear interpolation in the whitened coordinates and linear interpolation between the two neighboring density nodes.
The tables are stored in ``jesterTOV/inference/data/koehn2024/pqcd_star.npz``.

For both likelihoods, EOSs that cannot be matched to pQCD receive a log-likelihood of :math:`-1000` instead of :math:`-\infty`, which keeps the sampler numerically stable.

Usage
-----

.. code-block:: yaml

   likelihoods:
     - type: "pqcd"
       enabled: true
       marginalise_extensions: false  # true selects pQCD*

Further resources
-----------------

* API reference: :class:`jesterTOV.inference.likelihoods.pqcd.PQCDLikelihood` and :class:`jesterTOV.inference.likelihoods.pqcd.PQCDStarLikelihood`
* Config class for usage in Bayesian inference workflows: :class:`jesterTOV.inference.config.schemas.likelihoods.PQCDLikelihoodConfig`

.. rubric:: References

.. bibliography::
   :filter: docname in docnames
