.. _overview-likelihoods:

Likelihood constraints
======================

JESTER supports multiple observational constraints from multi-messenger astronomy to constrain the neutron star equation of state. These likelihoods can be combined in Bayesian inference.

Base class
-----------

Information about how the base likelihood class is implemented. Useful for those wishing to know how to extend ``jester`` and add new likelihoods.

:doc:`likelihoods/base_class`

Chiral effective field theory (ChiEFT)
-----------------------------------------

Chiral effective field theory constraints on low-density nuclear matter.

:doc:`likelihoods/chieft`

Perturbative QCD
----------------

Constraints from perturbative QCD at very high densities, matched to the EOS at its TOV density (pQCD and pQCD\ :math:`*`).

:doc:`likelihoods/pqcd`

Symmetry energy from atomic nuclei
----------------------------------

Neutron-skin thicknesses from PREX-II and CREX, and the dipole polarizability of :math:`^{208}`\ Pb, as constraints on the symmetry energy parameters.

:doc:`likelihoods/rex`

Heavy-ion collisions
--------------------

Pressure constraint between :math:`0.5` and :math:`2.5\,n_{\rm{sat}}` from the ASY-EOS experiment.

:doc:`likelihoods/hic`

Radio Timing
------------

High-precision pulsar mass measurements.

:doc:`likelihoods/radio`

Black widow pulsar
------------------

Mass of the rapidly spinning pulsar PSR J0952-0607, compared to the maximum mass of a star rotating at :math:`707` Hz.

:doc:`likelihoods/black_widow`

NICER
-----

X-ray timing constraints on mass and radius (PSR J0030+0451, PSR J0740+6620).

:doc:`likelihoods/nicer`

X-ray spectra
-------------

Mass-radius posteriors from thermonuclear bursts, quiescent low-mass X-ray binaries, and HESS J1731-347, tabulated on a grid.

:doc:`likelihoods/mr_table`

Gravitational Waves
-------------------

Binary neutron star merger observations (GW170817, etc.).

:doc:`likelihoods/gw`

Gamma-ray burst GRB211211A
--------------------------

Ejecta mass of GRB211211A, assuming it originated from a binary neutron star merger.

:doc:`likelihoods/grb211211a`

Postmerger collapse of GW170817
-------------------------------

Upper limit on the maximum mass from the collapse of the remnant of GW170817 to a black hole.

:doc:`likelihoods/postmerger`

Mock likelihoods
----------------

Synthetic bivariate Gaussian mass-radius observations for testing the inference pipeline and for mock-data studies.

:doc:`likelihoods/mock_mr`

.. toctree::
   :hidden:

   likelihoods/base_class
   likelihoods/chieft
   likelihoods/pqcd
   likelihoods/rex
   likelihoods/hic
   likelihoods/radio
   likelihoods/black_widow
   likelihoods/nicer
   likelihoods/mr_table
   likelihoods/gw
   likelihoods/grb211211a
   likelihoods/postmerger
   likelihoods/mock_mr
