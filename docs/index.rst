JESTER documentation
====================

*JAX-accelerated equation of state inference and TOV solvers*

``jester`` performs fast and accurate Bayesian inference on the neutron star equation of state (EOS) using GPU-accelerated TOV solvers and samplers through ``jax``.

Try it out - no installation required!
========================================

.. raw:: html

   <div class="jcb jcb-landing">
     <a class="jcb-shiny" href="config_builder/index.html"><span class="jcb-shiny-icon">▶</span>Build your own jester run</a>
   </div>

Build your own ``jester`` run: pick an EOS model, the observations you want to analyse and a sampler in the :doc:`configuration builder <config_builder/index>`, and run the result on a Google Colab GPU with one click — no installation required.
Inferring the neutron star equation of state from GW170817 takes about 15 minutes there.

What's in ``jester``?
=======================

``jester`` combines flexible EOS parametrizations with GPU-accelerated TOV solvers and modern Bayesian samplers.
See the :doc:`overview/` guide for detailed explanations about what is implemented in the code.

.. grid:: 2
    :class-container: component-grid

    .. grid-item:: 🧮 :doc:`EOS models <overview/eos>`

       Parametrize the equation of state of neutron star matter

       - :doc:`Metamodel <overview/eos/metamodel>`
       - :doc:`Metamodel + CSE <overview/eos/metamodel_cse>`
       - :doc:`Spectral expansion <overview/eos/spectral>`

    .. grid-item:: ⚙️ :doc:`TOV solvers <overview/tov_solvers>`

       Integrate neutron star structure equations

       - :doc:`General Relativity <overview/tov/gr>`
       - :doc:`Pressure anisotropy <overview/tov/anisotropy>`
       - :doc:`Modified gravity theories <overview/tov/scalar_tensor>`

    .. grid-item:: 🔭 :doc:`Likelihood constraints <overview/likelihoods>`

       Multi-messenger astronomical observations

       - :doc:`Nuclear experiments (chiEFT) <overview/likelihoods/chieft>`
       - :doc:`Radio timing (mass measurements) <overview/likelihoods/radio>`
       - :doc:`NICER mass-radius <overview/likelihoods/nicer>`
       - :doc:`Gravitational waves <overview/likelihoods/gw>`
       - :doc:`Mock mass-radius <overview/likelihoods/mock_mr>`

    .. grid-item:: 📊 :doc:`Samplers <overview/samplers>`

       GPU-accelerated Bayesian inference

       - :doc:`Sequential Monte Carlo <overview/samplers/smc>`
       - :doc:`Nested Sampling <overview/samplers/nested_sampling>`
       - :doc:`EOS Reweighting <overview/samplers/eos_reweighting>`


Curious for more?
==================

* Check out the :doc:`examples/eos_tov/eos_tov` to get familiar with using ``jester`` for generating EOSs and solving TOV equations.
* Get familiar with the Bayesian inference workflow, starting from the :doc:`inference/quickstart` guide.
* Dive into the code itself in the API reference of :doc:`api/jesterTOV`
* Do you have your own EOS set, and you just wish to compute their likelihoods according to multimessenger data? Check out the example in :doc:`examples/inference/reweighting/reweighting`: it only takes 1 minute on a laptop to process 10k samples.

Installation
=============

``jester`` is not on PyPI yet. Install the latest version by cloning the repository::

    git clone https://github.com/nuclear-multimessenger-astronomy/jester

We recommend using ``uv`` for managing the Python environment and installing the package. Once ``uv`` is installed, create a virtual environment e.g. as follows::

   uv venv --python=3.12            # Specify the Python version, if desired (optional)
   source .venv/bin/activate        # Activate the virtual environment to access the installed dependencies 

The package can then be installed directly or in editable mode in case you want to modify the code or contribute to the development of ``jester``::

    cd jester
    uv pip install -e .             # Basic install for the core functionality (CPU-only)

Extra dependencies can be installed as follows::

    uv pip install -e ".[cuda12]"   # For GPU support (fast sampling)
    uv pip install -e ".[dev]"      # For developers (work on documentation, run tests,...)

Or using ``uv`` also as follows::

    uv sync
    uv sync --extra cuda12   # For GPU support (fast sampling)
    uv sync --extra dev      # For developers (work on documentation, run tests,...)

To run Bayesian inference, make sure to install support for CUDA or upgrade ``jax`` according to the
`jax documentation page <https://docs.jax.dev/en/latest/installation.html>`_.
This should work fine by specifying the appropriate extra (``.[cuda12]``) when installing with ``uv``.

Having trouble? Check out the :doc:`developer_guide/faq`.


Contents
========

.. toctree::
   :maxdepth: 2
   :caption: Overview

   overview/eos
   overview/tov_solvers
   overview/likelihoods
   overview/samplers

.. toctree::
   :maxdepth: 2
   :caption: Basic examples

   examples/eos_tov/eos_tov
   examples/eos_tov/automatic_differentiation
   examples/eos_tov/prior_predictive

.. toctree::
   :maxdepth: 2
   :caption: Bayesian inference guide

   config_builder/index
   inference/quickstart
   inference/yaml_reference
   inference/workflow
   inference/analyze_bns
   inference/training_flows
   inference/cit_cluster
   examples/inference/result
   examples/inference/reweighting/reweighting

.. toctree::
   :maxdepth: 2
   :caption: API reference

   api/jesterTOV

.. toctree::
   :maxdepth: 2
   :caption: Developer guide

   developer_guide/faq
   developer_guide/adding_new_eos
   developer_guide/adding_new_tov
   developer_guide/adding_new_likelihood
   developer_guide/adding_new_reference
   developer_guide/documentation_guide

.. toctree::
   :maxdepth: 2
   :caption: Miscellaneous

   citing
   acknowledgements

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

