r"""Paths of the data files and flows that ship in the jester repository."""

from __future__ import annotations

from pathlib import Path

#: Repository root (the directory that contains the ``jesterTOV`` package).
REPO_ROOT: Path = Path(__file__).resolve().parents[3]


def resolve_repo_path(path: str, what: str) -> str:
    """Resolve ``path`` against the working directory, then the repository root.

    Paths in the documentation are given relative to the root of the JESTER
    repository (e.g. ``jesterTOV/inference/flows/models/nicer/j0437/stammler``),
    so that they can be copied into a config file regardless of where the
    inference is launched from.
    """
    candidate = Path(path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    if not candidate.is_absolute():
        repo_candidate = REPO_ROOT / candidate
        if repo_candidate.exists():
            return str(repo_candidate.resolve())
    raise FileNotFoundError(
        f"{what} not found: '{path}'. Relative paths are looked up in the working "
        f"directory and in the JESTER repository root ({REPO_ROOT})."
    )


def is_shipped_dir(path: str, relative_dir: str) -> bool:
    """Whether ``path`` loads the shipped directory ``relative_dir``.

    The path is resolved as the likelihoods resolve it, so a directory
    elsewhere that merely has the same name does not count.
    """
    try:
        resolved = resolve_repo_path(path, "Directory")
    except FileNotFoundError:
        return False
    return Path(resolved) == (REPO_ROOT / relative_dir).resolve()
