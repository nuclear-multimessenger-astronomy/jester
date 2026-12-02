.. _likelihood-nicer:

NICER constraints
=================

NICER (Neutron star Interior Composition Explorer) is a NASA X-ray telescope on the International Space Station that measures X-ray pulse profiles from millisecond pulsars.
By modelling the X-ray emission from hot spots on the neutron star surface, NICER constrains the stellar mass and radius simultaneously, providing direct input for equation-of-state inference.

JESTER currently supports five pulsars observed by NICER:

* **PSR J0030+0451**
* **PSR J0437-4715**
* **PSR J0614-3329**
* **PSR J0740+6620**
* **PSR J1614-2230**

The figure below shows the mass-radius posteriors for the five supported pulsars, with filled contours at the 68% and 90% credible intervals. Where both the Amsterdam and Maryland groups have analysed a pulsar, the most recent headline analysis of each group is shown.
Below, we provide more details on the datasets that are available for each pulsar, and how to use them in ``jester``.

.. plot:: overview/likelihoods/nicer_mr_plot.py

   Mass-radius posteriors from NICER for the five supported pulsars.
   Filled contours show the 68% (darker) and 90% (lighter) credible intervals
   from samples of the trained flows.
   Each pulsar is shown in a single colour (filled squares in the legend);
   for each group the most recent headline analysis is shown, with solid
   contours for Amsterdam and dashed contours for Maryland.

----

Likelihood
----------

For each pulsar, JESTER uses a normalizing flow trained on the published M-R posterior samples.
The flow learns the joint density :math:`p(M, R \mid \text{data})` for a given analysis group and hotspot model.
Pretrained flows are shipped with the ``jester`` repository along with the posterior samples downloaded from Zenodo releases.
The flows are stored in ``jesterTOV/inference/flows/models/nicer/`` (see :ref:`nicer-analyses`).

When evaluating the likelihood for a candidate EOS, the computation proceeds as follows.
At initialization, a fixed set of :math:`N` masses :math:`M^{(i)}` is drawn once from the marginal mass distribution of the flow.
For each EOS evaluation, the radius :math:`R_\mathrm{EOS}(M^{(i)})` is obtained by linear interpolation along the EOS M-R curve at each pre-sampled mass.
The per-group log-likelihood is

.. math::

   \log \mathcal{L} = \log \left[ \frac{1}{N} \sum_{i=1}^{N}
       p_\mathrm{flow} \!\left(M^{(i)},\, R_\mathrm{EOS}(M^{(i)})\right) \right] ,

evaluated numerically as :math:`\mathrm{logsumexp}_i\!\left(\log p_\mathrm{flow}^{(i)}\right) - \log N`.
If multiple analysis groups are used (e.g. Amsterdam and Maryland for PSR J0030+0451), the final log-likelihood averages over groups (with equal weights) in the same way as the above equation.

Mass samples that exceed :math:`M_\mathrm{TOV}` receive a large negative penalty, if enabled by the user (switched off by default).

The pre-sampling at initialization fixes the mass grid for the entire run, which ensures deterministic and smooth likelihood evaluations — important for sampler convergence.

The default implementation is :class:`~jesterTOV.inference.likelihoods.nicer.NICERLikelihood` (flow-based).
A legacy :class:`~jesterTOV.inference.likelihoods.nicer.NICERKDELikelihood` based on kernel density estimation of the raw posterior samples is also available for comparison.

----

.. _nicer-analyses:

Analyses and flows
------------------

JESTER ships one normalizing flow per published NICER analysis, trained on the
headline mass-radius posterior of that paper. Only the headline result is used:
the hot-spot model and data set that the authors present as their main result.
Each analysis has its own directory, named after the pulsar and the first author
of the paper, which holds both the training data and the trained flow:

.. code-block:: text

   jesterTOV/inference/flows/models/nicer/<pulsar>/<first author>/
       samples.npz        # headline M-R posterior samples (training data)
       config.yaml        # flow training configuration
       flow_weights.eqx   # trained flow
       flow_kwargs.json
       metadata.json
       figures/           # corner plot and training losses

The tables below list the available analyses for each pulsar, with links to the
paper on INSPIRE-HEP and to the data release on Zenodo, the headline model and
mass and radius (68% credible intervals) as quoted in the paper, and the flow
directory. Copy the flow directory into the ``amsterdam_model_dir`` or
``maryland_model_dir`` field of a configuration file. Relative paths are looked
up first in the working directory and then in the root of the JESTER
repository, so these paths work from any directory:

.. code-block:: yaml

   likelihoods:
     - type: nicer
       pulsars:
         - name: J0437
           amsterdam_model_dir: jesterTOV/inference/flows/models/nicer/j0437/stammler
           maryland_model_dir: jesterTOV/inference/flows/models/nicer/j0437/miller

The example configurations use the most recent analysis of each group, which
are also the analyses shown in the figure above.

.. include:: nicer_tables.inc

Reproducing the flows
---------------------

The script ``jesterTOV/inference/data/NICER/download_nicer.py`` reproduces the
contents of the flow directories. It downloads the Zenodo file that holds the
headline samples of each analysis, extracts the mass and radius, and stores at
most 100,000 equal-weight samples in ``samples.npz``. Weighted samples (raw
MultiNest chains and the weighted Maryland releases) are importance-resampled
into an equal-weight posterior. The script then writes ``config.yaml``, and
trains the flow if ``TRAIN_FLOWS = True`` is set at the top of the script:

.. code-block:: bash

   uv run python jesterTOV/inference/data/NICER/download_nicer.py

A single flow can be retrained with ``train_jester_flow``, which takes about a
minute on a laptop CPU:

.. code-block:: bash

   uv run train_jester_flow jesterTOV/inference/flows/models/nicer/j0437/stammler/config.yaml

The downloads are cached in ``jesterTOV/inference/data/NICER/zenodo_data/``,
which is not tracked by git. Most files are a few megabytes, but for two
analyses the headline samples are only released inside a large archive: about
7 GB for Vinciguerra et al. and 8 GB for Riley et al. 2021. The analyses
themselves, with their Zenodo files and headline values, are listed in
``jesterTOV/inference/data/nicer_analyses.py``. The test suite checks that the
extracted samples reproduce the headline values of each paper and that each
flow reproduces its training samples.

Loading the samples
^^^^^^^^^^^^^^^^^^^

The training samples can be loaded directly:

.. code-block:: python

   import json
   import numpy as np

   data = np.load("jesterTOV/inference/flows/models/nicer/j0437/stammler/samples.npz")
   mass = data["mass"]        # solar masses
   radius = data["radius"]    # km
   metadata = json.loads(str(data["metadata"]))  # paper, model, Zenodo record, ...

Pulsars without flows
---------------------

The following NICER analyses are deliberately not included:

* **PSR J2124-3358** (González-Caniulef et al. 2026, `arXiv:2607.03721 <https://arxiv.org/abs/2607.03721>`_; `Zenodo 20640366 <https://zenodo.org/records/20640366>`_): at the time of writing, the posterior samples for this pulsar are not yet public.
* **PSR J1231-1411** (Salmi et al. 2024, `ApJ 976, 58 <https://inspirehep.net/literature/2831873>`_; `Zenodo 13358349 <https://zenodo.org/records/13358349>`_): samples are public, but we know from private communication that they are probably not suitable for equation-of-state inference, so they are not used here.
