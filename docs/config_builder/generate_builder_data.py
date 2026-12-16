"""Write the data file used by the configuration builder page.

The configuration builder (``docs/config_builder/index.md``) is a static page
whose JavaScript needs the field names, types and default values of the
inference configuration. Rather than copying those by hand, this script reads
them from the Pydantic schemas in ``jesterTOV.inference.config`` at docs build
time, together with the NICER analysis registry, the GW flow presets and the
available crusts. It writes ``docs/_static/config_builder/builder_data.js``,
which is gitignored.

Run it by hand with ``uv run python docs/config_builder/generate_builder_data.py``.
It is called from ``docs/conf.py``.
"""

from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from jesterTOV.eos.crust import Crust
from jesterTOV.inference.citations import CITATIONS, NOTES, load_references
from jesterTOV.inference.citations.bibtex import HEADER as BIBTEX_HEADER
from jesterTOV.inference.citations.match import DEFAULT_CHIEFT_FILES
from jesterTOV.inference.citations.registry import RADIO_MEASUREMENTS
from jesterTOV.inference.config import schema
from jesterTOV.inference.data.nicer_analyses import NICER_ANALYSES
from jesterTOV.inference.data.gw_flows import GW_FLOWS
from jesterTOV.inference.likelihoods.factory import GW_EVENT_PRESETS

OUTPUT_FILE = (
    Path(__file__).resolve().parent.parent
    / "_static"
    / "config_builder"
    / "builder_data.js"
)

# Config classes exposed in the builder, keyed by their ``type`` value.
# The deprecated ``constraints`` and the unimplemented ``rex`` likelihoods are
# left out on purpose, as is the ``eos-reweighting`` sampler, which uses a
# different top-level configuration.
EOS_CLASSES: dict[str, type[BaseModel]] = {
    "metamodel": schema.MetamodelEOSConfig,
    "metamodel_cse": schema.MetamodelCSEEOSConfig,
    "metamodel_peak_cse": schema.MetamodelPeakCSEEOSConfig,
    "spectral": schema.SpectralEOSConfig,
}
TOV_CLASSES: dict[str, type[BaseModel]] = {
    "gr": schema.GRTOVConfig,
    "anisotropy": schema.AnisotropyTOVConfig,
}
LIKELIHOOD_CLASSES: dict[str, type[BaseModel]] = {
    "gw": schema.GWLikelihoodConfig,
    "nicer": schema.NICERLikelihoodConfig,
    "radio": schema.RadioLikelihoodConfig,
    "chieft": schema.ChiEFTLikelihoodConfig,
    "mock_mr": schema.MockMassRadiusLikelihoodConfig,
    "constraints_eos": schema.EOSConstraintsLikelihoodConfig,
    "constraints_tov": schema.TOVConstraintsLikelihoodConfig,
    "constraints_esym": schema.EsymConstraintsLikelihoodConfig,
    "constraints_gamma": schema.GammaConstraintsLikelihoodConfig,
    "zero": schema.ZeroLikelihoodConfig,
}
SAMPLER_CLASSES: dict[str, type[BaseModel]] = {
    "smc-rw": schema.SMCRandomWalkSamplerConfig,
    "blackjax-ns-aw": schema.BlackJAXNSAWConfig,
}

# Top-level fields of InferenceConfig with a scalar value.
GENERAL_FIELDS = ("seed", "dry_run", "validate_only", "debug_nans")


def _describe_annotation(annotation: Any) -> dict[str, Any]:
    """Reduce a field annotation to what the builder needs to draw an input."""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        info: dict[str, Any] = (
            _describe_annotation(args[0]) if len(args) == 1 else {"kind": "other"}
        )
        info["nullable"] = True
        return info
    if origin is Literal:
        return {"kind": "enum", "options": list(get_args(annotation))}
    for python_type, kind in (
        (bool, "bool"),
        (int, "int"),
        (float, "float"),
        (str, "str"),
    ):
        if annotation is python_type:
            return {"kind": kind}
    return {"kind": "other"}


def describe_model(model: type[BaseModel]) -> dict[str, dict[str, Any]]:
    """Return ``{field: {kind, default, required, description, ...}}`` for a model."""
    fields: dict[str, dict[str, Any]] = {}
    for name, field in model.model_fields.items():
        info = _describe_annotation(field.annotation)
        required = field.default is PydanticUndefined and field.default_factory is None
        info["required"] = required
        info["default"] = None if required or field.default_factory else field.default
        info["description"] = field.description or ""
        fields[name] = info
    return fields


def citation_data() -> dict[str, Any]:
    """The citation registry and its BibTeX, for the citations panel of the builder."""
    references = load_references()
    keys = {ref.key for refs in CITATIONS.values() for ref in refs}
    return {
        "components": {
            c: [[r.key, r.reason] for r in refs] for c, refs in CITATIONS.items()
        },
        "notes": NOTES,
        "header": list(BIBTEX_HEADER),
        "default_chieft_files": DEFAULT_CHIEFT_FILES,
        "radio_measurements": RADIO_MEASUREMENTS,
        "bibtex": {k: references[k] for k in sorted(keys)},
    }


def build_data() -> dict[str, Any]:
    """Collect everything the builder reads from jester."""
    general_all = describe_model(schema.InferenceConfig)
    nicer: dict[str, dict[str, Any]] = {}
    for a in NICER_ANALYSES:
        entry = nicer.setdefault(a.pulsar, {"psr_name": a.psr_name, "analyses": []})
        entry["analyses"].append(
            {
                "author": a.author,
                "label": a.label,
                "group": a.group,
                "arxiv": a.arxiv_id,
                "data": a.data,
                "model": a.model,
                "model_dir": f"jesterTOV/inference/flows/models/nicer/{a.pulsar}/{a.author}",
                "mass": [a.mass.median, a.mass.plus, a.mass.minus],
                "radius": [a.radius.median, a.radius.plus, a.radius.minus],
            }
        )
    return {
        "general": {k: general_all[k] for k in GENERAL_FIELDS},
        "eos": {k: describe_model(v) for k, v in EOS_CLASSES.items()},
        "tov": {k: describe_model(v) for k, v in TOV_CLASSES.items()},
        "likelihoods": {k: describe_model(v) for k, v in LIKELIHOOD_CLASSES.items()},
        "samplers": {k: describe_model(v) for k, v in SAMPLER_CLASSES.items()},
        "postprocessing": describe_model(schema.PostprocessingConfig),
        "gw_events": sorted(GW_EVENT_PRESETS),
        "gw_flows": {
            event: [
                {
                    "name": f.name,
                    "label": f.label,
                    "model_dir": f.relative_model_dir,
                    "default": f.default,
                }
                for f in GW_FLOWS
                if f.event == event
            ]
            for event in sorted(GW_EVENT_PRESETS)
        },
        "nicer_pulsars": nicer,
        "crusts": sorted(Crust.list_available()),
        "citations": citation_data(),
    }


def write_builder_data(output_file: Path = OUTPUT_FILE) -> Path:
    """Write the builder data as a script that works in a browser and in node."""
    data = json.dumps(build_data(), indent=1, sort_keys=True)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        "// Generated by docs/config_builder/generate_builder_data.py. Do not edit.\n"
        f"var JESTER_BUILDER_DATA = {data};\n"
        'if (typeof module !== "undefined") { module.exports = JESTER_BUILDER_DATA; }\n'
    )
    return output_file


if __name__ == "__main__":
    print(f"Wrote {write_builder_data()}")
