r"""Read the shipped BibTeX and write the citations of a configuration as BibTeX."""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from jesterTOV.inference.citations.match import CitationReport

#: BibTeX of every key in the registry, fetched by ``fetch_references.py``.
REFERENCES_FILE: Path = Path(__file__).with_name("references.bib")

#: First lines of every BibTeX output.
HEADER: tuple[str, ...] = (
    "% BibTeX for a jester run, matched to its configuration by jester.",
    "% The entries come from INSPIRE-HEP; software and data releases that INSPIRE-HEP does not list come from Zenodo or their DOI.",
)

_ENTRY_START = re.compile(r"^@\w+\{([^,\s]+),", re.MULTILINE)


def parse_bibtex(text: str) -> dict[str, str]:
    """Split BibTeX text into entries, keyed by their citation key.

    Each entry runs from its ``@type{key,`` line to the line before the next
    entry; text before the first entry is ignored.
    """
    starts = list(_ENTRY_START.finditer(text))
    entries = {}
    for match, nxt in zip(starts, starts[1:] + [None]):
        end = nxt.start() if nxt is not None else len(text)
        body = text[match.start() : end].strip()
        # Drop comment lines that belong to the next entry.
        lines = body.splitlines()
        while lines and lines[-1].lstrip().startswith("%"):
            lines.pop()
        entries[match.group(1)] = "\n".join(lines).strip()
    return entries


@cache
def load_references() -> dict[str, str]:
    """BibTeX entries shipped with jester, keyed by INSPIRE-HEP key."""
    return parse_bibtex(REFERENCES_FILE.read_text(encoding="utf-8"))


def format_bibtex(
    report: CitationReport, references: dict[str, str] | None = None
) -> str:
    """BibTeX text for a citation report.

    Every entry is preceded by one ``% JESTER CITATION:`` line per reason it is
    cited for. Notes on parts of the configuration without a known reference
    come first, as ``% JESTER NOTE:`` lines.

    Parameters
    ----------
    report : CitationReport
        Output of :func:`jesterTOV.inference.citations.collect_citations`.
    references : dict[str, str] | None
        BibTeX entries by key. Defaults to the entries shipped with jester.

    Returns
    -------
    str
        The BibTeX text, ending with a newline.
    """
    references = load_references() if references is None else references
    lines = list(HEADER)
    lines += [f"% JESTER NOTE: {note}" for note in report.notes]
    for entry in report.entries:
        lines.append("")
        lines += [f"% JESTER CITATION: {reason}" for reason in entry.reasons]
        lines.append(references[entry.key])
    return "\n".join(lines) + "\n"
