---
html_theme.sidebar_secondary.remove: true
---

(config-builder)=
# Configuration builder

Every jester run is set up by two small text files, as the example in the {doc}`../inference/quickstart` shows: `config.yaml`, which chooses the EOS model, the TOV solver, the data, the sampler and the plots, and `prior.prior`, which sets the prior of every parameter.
This page writes both for you.
Click through the steps below: each option starts at its default value and links to its documentation, which opens in a new tab so you keep your work here.
Your choices are saved in your browser.

When you are done, the button at the bottom opens a Google Colab notebook that installs jester and runs your configuration on a free GPU, so you do not need to install anything or have access to a cluster.

```{raw} html
<div id="jcb-app" class="jcb">
  <p><em>Loading the configuration builder. This page needs JavaScript.</em></p>
</div>
<script src="../_static/config_builder/builder_data.js"></script>
<script src="../_static/config_builder/builder_core.js"></script>
<script src="../_static/config_builder/builder_ui.js"></script>
```

## More information

The builder only writes text files: nothing is sent anywhere.
The fields, their types and their default values are read from the configuration schema of jester when this documentation is built, so they match the version of jester that the documentation describes.
For the meaning of every field, see the {doc}`../inference/yaml_reference`.
Next to the files, the `references.bib` tab lists the papers that work with this configuration should cite, as BibTeX from INSPIRE-HEP; `jester_citations config.yaml` writes the same file for any configuration.

The Colab notebook lives at `docs/config_builder/jester_colab.ipynb` in the repository.
The "Run it on Google Colab" button copies a code cell that writes your files and opens this notebook; pasting that cell over the configuration cell of the notebook is the only manual step.
The "Notebook cell" tab shows the same cell, so you can also read it and copy it from there.
The "Download notebook" button instead gives you a copy of the notebook with your files already inside, which you can open in Colab with *File > Upload notebook*.

The defaults are sized for the free Colab GPU: 2000 particles, 10 MCMC steps per tempering level and 200 masses per GW evaluation.
The two presets, GW170817 and the full multi-messenger analysis, keep these reduced settings.
Production runs use more particles and more masses, and need a stronger GPU.
