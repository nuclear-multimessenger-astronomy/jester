r"""Which papers each part of a jester configuration should cite.

A configuration is broken into *components*, identified by strings such as
``"eos:metamodel_cse"``, ``"crust:DH"``, ``"radio:J0740+6620"``,
``"nicer:j0437/stammler"``, ``"gw:GW170817"`` or ``"sampler:smc-rw"``.
:data:`CITATIONS` maps each component to the papers it should cite, with the
reason for each one. The BibTeX of every key lives in ``references.bib`` next to
this file, fetched from INSPIRE-HEP by ``fetch_references.py``.

The configuration builder in the documentation reads this registry at build
time, so the citations it shows always match the ones jester gives for the same
configuration. Only the step that turns a configuration into component names
is written twice, once here (:mod:`jesterTOV.inference.citations.match`) and once
in ``docs/_static/config_builder/builder_core.js``.
"""

from __future__ import annotations

from typing import NamedTuple

from jesterTOV.inference.data.gw_flows import GW_FLOWS, REANALYSIS_KEY
from jesterTOV.inference.data.nicer_analyses import NICER_ANALYSES


class Reference(NamedTuple):
    """One paper to cite and the reason it is cited.

    Attributes
    ----------
    key : str
        INSPIRE-HEP BibTeX key, e.g. ``"Wouters:2025zju"``.
    reason : str
        What the paper is cited for, written after ``JESTER CITATION:`` in the
        BibTeX output.
    """

    key: str
    reason: str


#: INSPIRE-HEP key of the jester paper, cited by every configuration.
JESTER_KEY: str = "Wouters:2025zju"

_METAMODEL = (
    Reference(
        "Margueron:2017eqc", "metamodel EOS, built from nuclear empirical parameters"
    ),
    Reference(
        "Margueron:2017lup", "metamodel EOS, built from nuclear empirical parameters"
    ),
    Reference(
        "Somasundaram:2020chb", "low-density correction of the metamodel used in jester"
    ),
    Reference(
        "Grams:2021lzx",
        "isospin dependence of the low-density correction of the metamodel",
    ),
)

_GR_TOV = (
    Reference("Tolman:1939jz", "TOV equations"),
    Reference("Oppenheimer:1939ne", "TOV equations"),
    Reference(
        "Hinderer:2007mb", "tidal deformability and Love number of neutron stars"
    ),
    Reference("Flanagan:2007ix", "tidal deformability in gravitational-wave signals"),
    Reference(
        "Hinderer:2009ca", "tidal deformability of neutron stars with realistic EOSs"
    ),
    Reference("Damour:2009vw", "relativistic tidal properties of neutron stars"),
)

_BLACKJAX = "Cabezas:2024blackjax"
_FLOWJAX = "ward2023flowjax"


def nicer_data_key(psr_name: str, author: str) -> str:
    """Key of the Zenodo data release of a NICER analysis, as in the jester paper."""
    return f"NICER_posterior_samples_Zenodo_{psr_name[:5]}_{author.capitalize()}"


#: Zenodo record of every NICER data release, by citation key. fetch_references.py
#: downloads their BibTeX from Zenodo.
ZENODO_RECORDS: dict[str, int] = {
    nicer_data_key(a.psr_name, a.author): a.zenodo_record for a in NICER_ANALYSES
}


def _nicer_citations() -> dict[str, tuple[Reference, ...]]:
    citations = {}
    for analysis in NICER_ANALYSES:
        reason = (
            f"posterior samples of PSR {analysis.psr_name} "
            f"({analysis.group.capitalize()} analysis, {analysis.label})"
        )
        data_reason = (
            f"public data release of the posterior samples of PSR {analysis.psr_name} "
            f"({analysis.label})"
        )
        citations[f"nicer:{analysis.key}"] = (
            Reference(analysis.inspire_texkey, reason),
            Reference(nicer_data_key(analysis.psr_name, analysis.author), data_reason),
        )
    return citations


#: What the paper behind each GW flow is cited for, by INSPIRE-HEP key.
_GW_SAMPLE_REASONS: dict[str, str] = {
    "LIGOScientific:2018mvr": "GWTC-1 posterior samples behind jester's {flow} flow",
    "LIGOScientific:2018hze": "posterior samples behind jester's {flow} flow",
    "LIGOScientific:2020aai": "posterior samples behind jester's {flow} flow",
    "LIGOScientific:2021usb": "GWTC-2.1 posterior samples behind jester's {flow} flow",
    REANALYSIS_KEY: "IMRPhenomXP_NRTidalv3 re-analysis behind jester's {flow} flow",
}


def _gw_flow_citations() -> dict[str, tuple[Reference, ...]]:
    citations = {}
    for flow in GW_FLOWS:
        refs = [
            Reference(
                flow.inspire_texkey,
                _GW_SAMPLE_REASONS[flow.inspire_texkey].format(flow=flow.name),
            )
        ]
        if flow.waveform == "IMRPhenomXP_NRTidalv3":
            refs += [
                Reference("Colleoni:2023ple", "IMRPhenomXP_NRTidalv3 waveform model"),
                Reference("Abac:2023ujg", "NRTidalv3 tidal model"),
            ]
        citations[f"gw:{flow.event}/{flow.name}"] = tuple(refs)
    return citations


#: Mass [Msun] and 1-sigma uncertainty that the papers of each ``radio:<pulsar>``
#: component report. Another mass for the same pulsar gives a note instead.
RADIO_MEASUREMENTS: dict[str, tuple[float, float]] = {
    "J1614-2230": (1.937, 0.014),
    "J0740+6620": (2.08, 0.07),
}

#: Papers to cite for each component of a configuration.
CITATIONS: dict[str, tuple[Reference, ...]] = {
    "jester": (
        Reference(
            JESTER_KEY, "the jester code, cite it in every work that uses jester"
        ),
        Reference("frostig2018compiling", "JAX, which jester is built on"),
        Reference("kidger2021on", "Diffrax, which solves the TOV equations in jester"),
    ),
    # EOS models. A metamodel with an extension cites the metamodel as well.
    "eos:metamodel": _METAMODEL,
    "eos:metamodel_cse": (
        Reference(
            "Tews:2018iwm", "speed-of-sound extension (CSE) above the break density"
        ),
        Reference("Koehn:2024set", "metamodel+CSE setup that jester follows"),
    ),
    "eos:metamodel_peak_cse": (
        Reference("Greif:2018njt", "peakCSE speed-of-sound model"),
        Reference("Pang:2025fes", "peakCSE implementation and notation in jester"),
    ),
    "eos:spectral": (Reference("Lindblom:2010bb", "spectral EOS parametrization"),),
    # Crusts, by family (GMRS_* and MVCD_* share one paper each).
    "crust:DH": (Reference("Douchin:2001sv", "DH crust (Douchin and Haensel)"),),
    "crust:SLy": (Reference("Douchin:2001sv", "SLy crust (Douchin and Haensel)"),),
    "crust:BPS": (
        Reference("Baym:1971pw", "BPS crust (Baym, Pethick and Sutherland)"),
    ),
    "crust:GMRS": (Reference("Grams:2021lzx", "GMRS crust models"),),
    "crust:MVCD": (Reference("Mondal:2020cgu", "MVCD crust models"),),
    # TOV solvers. The anisotropy solver cites the GR equations as well.
    "tov:gr": _GR_TOV,
    "tov:anisotropy": (
        Reference("Pang:2025fes", "anisotropic neutron stars in jester"),
        Reference("Bowers:1974tgi", "Bowers-Liang anisotropy model"),
        Reference("Horvat:2010xf", "Horvat et al. anisotropy model"),
        Reference("Cosenza:1981myi", "Cosenza et al. anisotropy model"),
    ),
    # Likelihoods.
    "likelihood:chieft": (Reference("Koehn:2024set", "chiEFT likelihood"),),
    "likelihood:nicer": (
        Reference(
            _FLOWJAX, "FlowJAX, used for the normalizing flows of the NICER likelihood"
        ),
    ),
    "likelihood:gw": (
        Reference(
            _FLOWJAX, "FlowJAX, used for the normalizing flows of the GW likelihood"
        ),
    ),
    "chieft:default_band": (
        Reference(
            "Tews:2018kmu", "chiEFT calculations behind the default pressure band"
        ),
    ),
    "radio:J1614-2230": (
        Reference(
            "Demorest:2010bx", "mass measurement of PSR J1614-2230 (radio timing)"
        ),
        Reference("Shamohammadi:2022ttx", "mass of PSR J1614-2230 used by jester"),
    ),
    "radio:J0740+6620": (
        Reference(
            "NANOGrav:2019jur", "mass measurement of PSR J0740+6620 (radio timing)"
        ),
        Reference("Fonseca:2021wxt", "mass of PSR J0740+6620 used by jester"),
    ),
    **_nicer_citations(),
    # GW events (discovery papers) and, below, the flow chosen for each event.
    "gw:GW170817": (
        Reference("LIGOScientific:2017vwq", "discovery of GW170817"),
        Reference("LIGOScientific:2018hze", "properties of GW170817"),
    ),
    "gw:GW190425": (Reference("LIGOScientific:2020aai", "discovery of GW190425"),),
    **_gw_flow_citations(),
    # Samplers.
    "sampler:smc-rw": (
        Reference(_BLACKJAX, "BlackJAX, which provides the SMC sampler"),
    ),
    "sampler:blackjax-ns-aw": (
        Reference(_BLACKJAX, "BlackJAX, which provides the nested sampler"),
        Reference("Skilling:2006gxv", "nested sampling"),
        Reference("Prathaban:2025qgg", "acceptance-walk kernel of the nested sampler"),
    ),
}

#: Notes for parts of a configuration that jester has no reference for. They
#: are written as ``JESTER NOTE:`` lines at the top of the BibTeX output.
NOTES: dict[str, str] = {
    "crust": "No reference known for the crust '{name}': cite the source of its table.",
    "radio": "No reference known for the radio pulsar '{name}': cite the paper of its mass measurement.",
    "radio_mass": "No reference known for the mass you use for the radio pulsar '{name}': cite the paper of its mass measurement.",
    "nicer": "No reference known for the NICER flow '{path}' of {name}: cite the paper of its posterior samples.",
    "gw": "The GW event '{name}' uses your own posterior samples or flow: cite the paper of those samples.",
    "chieft": "The chiEFT likelihood uses your own pressure band: cite the calculations behind it.",
}
