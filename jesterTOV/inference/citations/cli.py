r"""Command-line entry point: ``jester_citations config.yaml [--output citations.bib]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from jesterTOV.inference.citations.bibtex import format_bibtex
from jesterTOV.inference.citations.match import collect_citations
from jesterTOV.inference.config.parser import load_config


def main(argv: list[str] | None = None) -> int:
    """Write the BibTeX of the papers a configuration should cite."""
    parser = argparse.ArgumentParser(
        prog="jester_citations",
        description="Write BibTeX for the papers that a jester configuration should cite.",
    )
    parser.add_argument("config", type=Path, help="Path to config.yaml")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .bib file (default: print it)",
    )
    args = parser.parse_args(argv)

    text = format_bibtex(collect_citations(load_config(args.config)))
    if args.output is None:
        sys.stdout.write(text)
    else:
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
