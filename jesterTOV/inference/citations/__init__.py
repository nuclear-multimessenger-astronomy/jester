r"""Citations for a jester run, matched to its configuration.

Every part of a configuration (EOS model, crust, TOV solver, each data set and
the sampler) is linked to the papers it should cite. The BibTeX comes from
INSPIRE-HEP and ships with jester, so no network access is needed:

.. code-block:: python

    from jesterTOV.inference.citations import collect_citations, format_bibtex
    from jesterTOV.inference.config.parser import load_config

    print(format_bibtex(collect_citations(load_config("config.yaml"))))

or, from the command line, ``jester_citations config.yaml``.
"""

from jesterTOV.inference.citations.bibtex import format_bibtex, load_references
from jesterTOV.inference.citations.match import (
    CitationReport,
    CitedReference,
    collect_citations,
    config_components,
)
from jesterTOV.inference.citations.registry import (
    CITATIONS,
    JESTER_KEY,
    NOTES,
    Reference,
)

__all__ = [
    "CITATIONS",
    "JESTER_KEY",
    "NOTES",
    "CitationReport",
    "CitedReference",
    "Reference",
    "collect_citations",
    "config_components",
    "format_bibtex",
    "load_references",
]
