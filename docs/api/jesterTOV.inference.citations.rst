``jesterTOV.inference.citations`` module
=========================================

.. currentmodule:: jesterTOV.inference.citations

Citations for a jester run, matched to its configuration.
Each part of a configuration (EOS model, crust, TOV solver, every data set and the sampler) is linked to the papers it should cite where jester knows them, and the jester paper is always cited first.
Data that jester has no reference for, such as your own flow, pressure band or pulsar mass, gives a ``JESTER NOTE`` at the top of the output instead.
In particular, for a GW event with ``from_npz_file`` or ``from_bilby_result``, you have to add the reference of the posterior samples yourself.
The BibTeX comes from INSPIRE-HEP and ships with jester in ``references.bib``, so no network access is needed.
From the command line, ``jester_citations config.yaml --output citations.bib`` writes the BibTeX of a configuration, and the configuration builder shows the same file below its output files.

To add a citation, add the key and its reason to :data:`~jesterTOV.inference.citations.registry.CITATIONS` and run ``uv run python -m jesterTOV.inference.citations.fetch_references`` to update ``references.bib``.
A new kind of component (for instance a new likelihood with per-event data) must also be handled in :func:`~jesterTOV.inference.citations.match.config_components` and in ``citationComponents`` in ``docs/_static/config_builder/builder_core.js``.

Matching and output
-------------------

.. autosummary::
   :toctree: _autosummary

   match.collect_citations
   match.config_components
   match.CitationReport
   match.CitedReference
   bibtex.format_bibtex
   bibtex.load_references

Registry
--------

.. autosummary::
   :toctree: _autosummary

   registry.Reference
   registry.CITATIONS
   registry.NOTES
   registry.RADIO_MEASUREMENTS
   registry.JESTER_KEY
