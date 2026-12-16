r"""Match a jester configuration to the papers it should cite.

:func:`config_components` lists the components of a configuration (see
:mod:`jesterTOV.inference.citations.registry`), and :func:`collect_citations`
looks them up and merges papers that are cited for several reasons.

``buildCitations`` in ``docs/_static/config_builder/builder_core.js`` repeats
:func:`config_components` for the configuration builder. Keep the two in step:
the builder tests compare their output on every builder scenario.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isclose
from pathlib import Path

from jesterTOV.inference.citations.registry import (
    CITATIONS,
    NOTES,
    RADIO_MEASUREMENTS,
)
from jesterTOV.inference.config.schema import InferenceConfig
from jesterTOV.inference.data.gw_flows import GWFlow, default_gw_flow, find_gw_flow
from jesterTOV.inference.data.nicer_analyses import NICER_ANALYSES
from jesterTOV.inference.data.repo_paths import REPO_ROOT, is_shipped_dir

#: Default chiEFT band files, relative to the repository root.
DEFAULT_CHIEFT_FILES: dict[str, str] = {
    "low_filename": "jesterTOV/inference/data/chiEFT/2402.04172/low.dat",
    "high_filename": "jesterTOV/inference/data/chiEFT/2402.04172/high.dat",
}


@dataclass
class CitedReference:
    """A paper in the output, with every reason it is cited for."""

    key: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class CitationReport:
    """The papers a configuration should cite, in order, and notes on gaps."""

    entries: list[CitedReference]
    notes: list[str]


def crust_component(crust_name: str) -> str:
    """Component of a crust; the GMRS_* and MVCD_* crusts share one each."""
    for family in ("GMRS", "MVCD"):
        if crust_name.startswith(f"{family}_"):
            return f"crust:{family}"
    return f"crust:{crust_name}"


def _nicer_component(model_dir: str) -> str | None:
    """Component of the shipped NICER analysis in ``model_dir``, if it is one."""
    for analysis in NICER_ANALYSES:
        if is_shipped_dir(model_dir, analysis.relative_model_dir):
            return f"nicer:{analysis.key}"
    return None


def _is_registered_measurement(name: str, mass_mean: float, mass_std: float) -> bool:
    """Whether the cited papers of a radio pulsar report this mass."""
    mean, std = RADIO_MEASUREMENTS[name]
    return isclose(mass_mean, mean) and isclose(mass_std, std)


def _gw_components(
    name: str, nf_model_dir: str | None, own_samples: bool, notes: list[str]
) -> list[str]:
    """Components of one GW event: its discovery papers and the flow it uses.

    Without ``nf_model_dir`` the event uses its default flow. Own posterior
    samples, or a directory that is not one of the shipped flows, give a note.
    """
    event = name.upper()
    components = [f"gw:{event}"] if f"gw:{event}" in CITATIONS else []
    flow: GWFlow | None
    if own_samples:
        flow = None
    elif nf_model_dir:
        flow = find_gw_flow(nf_model_dir)
    else:
        try:
            flow = default_gw_flow(event)
        except KeyError:
            flow = None
    if flow is not None and f"gw:{flow.event}/{flow.name}" in CITATIONS:
        components.append(f"gw:{flow.event}/{flow.name}")
    else:
        notes.append(NOTES["gw"].format(name=name))
    return components


def _is_default_chieft_file(path: str | None, which: str) -> bool:
    """Whether the chiEFT likelihood loads the shipped band file from ``path``."""
    if path is None:
        return True
    return Path(path).resolve() == (REPO_ROOT / DEFAULT_CHIEFT_FILES[which]).resolve()


def config_components(config: InferenceConfig) -> tuple[list[str], list[str]]:
    """Components of a configuration, in output order, and notes on unknown ones.

    Parameters
    ----------
    config : InferenceConfig
        A validated inference configuration.

    Returns
    -------
    tuple[list[str], list[str]]
        The component names, starting with ``"jester"``, and the notes for
        parts of the configuration that jester has no reference for.
    """
    components = ["jester"]
    notes: list[str] = []

    eos_type = config.eos.type
    if eos_type.startswith("metamodel"):
        components.append("eos:metamodel")
    if eos_type != "metamodel":
        components.append(f"eos:{eos_type}")
    crust = crust_component(config.eos.crust_name)
    if crust in CITATIONS:
        components.append(crust)
    else:
        notes.append(NOTES["crust"].format(name=config.eos.crust_name))

    if config.tov.type != "gr":
        components.append("tov:gr")
    components.append(f"tov:{config.tov.type}")

    for lk in config.likelihoods:
        if not lk.enabled:
            continue
        components.append(f"likelihood:{lk.type}")
        if lk.type == "chieft":
            if _is_default_chieft_file(
                lk.low_filename, "low_filename"
            ) and _is_default_chieft_file(lk.high_filename, "high_filename"):
                components.append("chieft:default_band")
            else:
                notes.append(NOTES["chieft"])
        elif lk.type == "radio":
            for pulsar in lk.pulsars:
                name = str(pulsar["name"]).strip()
                if f"radio:{name}" not in CITATIONS:
                    notes.append(NOTES["radio"].format(name=name))
                elif not _is_registered_measurement(
                    name, float(pulsar["mass_mean"]), float(pulsar["mass_std"])
                ):
                    notes.append(NOTES["radio_mass"].format(name=name))
                else:
                    components.append(f"radio:{name}")
        elif lk.type == "nicer":
            for pulsar in lk.pulsars:
                for key in ("amsterdam_model_dir", "maryland_model_dir"):
                    if key not in pulsar:
                        continue
                    component = _nicer_component(pulsar[key])
                    if component is not None:
                        components.append(component)
                    else:
                        notes.append(
                            NOTES["nicer"].format(path=pulsar[key], name=pulsar["name"])
                        )
        elif lk.type == "gw":
            for event in lk.events:
                own_samples = bool(event.from_bilby_result or event.from_npz_file)
                components += _gw_components(
                    event.name, event.nf_model_dir, own_samples, notes
                )

    components.append(f"sampler:{config.sampler.type}")
    return components, notes


def collect_citations(config: InferenceConfig) -> CitationReport:
    """The papers a configuration should cite, with the jester paper first.

    A paper cited for several components appears once, at its first place,
    with all of its reasons.
    """
    components, notes = config_components(config)
    entries: dict[str, CitedReference] = {}
    for component in components:
        for ref in CITATIONS.get(component, ()):
            entry = entries.setdefault(ref.key, CitedReference(ref.key))
            if ref.reason not in entry.reasons:
                entry.reasons.append(ref.reason)
    return CitationReport(entries=list(entries.values()), notes=notes)
