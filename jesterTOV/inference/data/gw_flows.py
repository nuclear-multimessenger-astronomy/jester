r"""Registry of the normalizing flows for GW events that ship with jester.

Each entry describes one trained flow under
``jesterTOV/inference/flows/models/gw_maf/<event>/<name>/``: the posterior
samples it was trained on, the paper those samples come from, and whether it is
the default flow of its event. The likelihood factory takes its defaults from
here, the citation registry its references, and the configuration builder in
the documentation the flows a user can choose from.
"""

from __future__ import annotations

from typing import NamedTuple

#: Directory of the GW flows, relative to the root of the jester repository.
GW_FLOW_ROOT: str = "jesterTOV/inference/flows/models/gw_maf"


class GWFlow(NamedTuple):
    """One trained GW flow and the posterior samples behind it.

    Attributes
    ----------
    event : str
        Event name, e.g. ``"GW170817"``.
    name : str
        Name of the flow directory, e.g. ``"gw170817_xp_nrtv3"``.
    label : str
        Short description shown in the configuration builder.
    inspire_texkey : str
        INSPIRE-HEP key of the paper that released the posterior samples.
    waveform : str
        Waveform model used for the posterior samples.
    default : bool
        Whether jester uses this flow when a configuration gives no ``nf_model_dir``.
    """

    event: str
    name: str
    label: str
    inspire_texkey: str
    waveform: str
    default: bool = False

    @property
    def relative_model_dir(self) -> str:
        """Flow directory relative to the root of the jester repository."""
        return f"{GW_FLOW_ROOT}/{self.event.lower()}/{self.name}"


_GWTC1 = "LIGOScientific:2018mvr"
_GW170817_PROPERTIES = "LIGOScientific:2018hze"
_GW190425 = "LIGOScientific:2020aai"
_GWTC2P1 = "LIGOScientific:2021usb"
#: Re-analysis of GW170817 and GW190425 with IMRPhenomXP_NRTidalv3 and the
#: default (uninformed, low-spin) priors of arXiv:2511.22987.
REANALYSIS_KEY: str = "Wouters:2025csq"

_PV2_NRT = "IMRPhenomPv2_NRTidal"
_XP_NRTV3 = "IMRPhenomXP_NRTidalv3"

GW_FLOWS: tuple[GWFlow, ...] = (
    # GW170817
    GWFlow("GW170817", "gw170817_gwtc1_lowspin", "LVK, GWTC-1, low spin", _GWTC1, _PV2_NRT, default=True),
    GWFlow("GW170817", "gw170817_gwtc1_highspin", "LVK, GWTC-1, high spin", _GWTC1, _PV2_NRT),
    GWFlow("GW170817", "gw170817_low_spin", "LVK, properties paper, low spin", _GW170817_PROPERTIES, _PV2_NRT),
    GWFlow("GW170817", "gw170817_high_spin", "LVK, properties paper, high spin", _GW170817_PROPERTIES, _PV2_NRT),
    GWFlow("GW170817", "gw170817_xp_nrtv3", "IMRPhenomXP_NRTidalv3 re-analysis, low spin", REANALYSIS_KEY, _XP_NRTV3),
    # GW190425
    GWFlow("GW190425", "gw190425_phenompnrt_ls", "LVK, discovery paper, IMRPhenomPv2_NRTidal, low spin", _GW190425, _PV2_NRT, default=True),
    GWFlow("GW190425", "gw190425_phenompnrt_hs", "LVK, discovery paper, IMRPhenomPv2_NRTidal, high spin", _GW190425, _PV2_NRT),
    GWFlow("GW190425", "gw190425_phenomdnrt_ls", "LVK, discovery paper, IMRPhenomD_NRTidal, low spin", _GW190425, "IMRPhenomD_NRTidal"),
    GWFlow("GW190425", "gw190425_phenomdnrt_hs", "LVK, discovery paper, IMRPhenomD_NRTidal, high spin", _GW190425, "IMRPhenomD_NRTidal"),
    GWFlow("GW190425", "gw190425_taylorf2_ls", "LVK, discovery paper, TaylorF2, low spin", _GW190425, "TaylorF2"),
    GWFlow("GW190425", "gw190425_taylorf2_hs", "LVK, discovery paper, TaylorF2, high spin", _GW190425, "TaylorF2"),
    GWFlow("GW190425", "gw190425_gwtc2p1_mixed_cosmo_imrphenompv2_nrtidal_lowspin", "LVK, GWTC-2.1, cosmological prior, low spin", _GWTC2P1, _PV2_NRT),
    GWFlow("GW190425", "gw190425_gwtc2p1_mixed_cosmo_imrphenompv2_nrtidal_highspin", "LVK, GWTC-2.1, cosmological prior, high spin", _GWTC2P1, _PV2_NRT),
    GWFlow("GW190425", "gw190425_gwtc2p1_mixed_nocosmo_imrphenompv2_nrtidal_lowspin", "LVK, GWTC-2.1, non-cosmological prior, low spin", _GWTC2P1, _PV2_NRT),
    GWFlow("GW190425", "gw190425_gwtc2p1_mixed_nocosmo_imrphenompv2_nrtidal_highspin", "LVK, GWTC-2.1, non-cosmological prior, high spin", _GWTC2P1, _PV2_NRT),
    GWFlow("GW190425", "gw190425_xp_nrtv3", "IMRPhenomXP_NRTidalv3 re-analysis, low spin", REANALYSIS_KEY, _XP_NRTV3),
)  # fmt: skip


def default_gw_flow(event: str) -> GWFlow:
    """Default flow of an event (case-insensitive name).

    Raises
    ------
    KeyError
        If jester ships no flow for the event.
    """
    for flow in GW_FLOWS:
        if flow.default and flow.event == event.upper():
            return flow
    raise KeyError(f"No default GW flow for event '{event}'")


def find_gw_flow(model_dir: str) -> GWFlow | None:
    """Shipped flow whose directory ``model_dir`` points to, or ``None``.

    The match uses the last two parts of the path (``<event>/<name>``), so it
    works for absolute paths as well as paths relative to the repository root.
    """
    parts = model_dir.replace("\\", "/").rstrip("/").split("/")
    tail = "/".join(parts[-2:])
    for flow in GW_FLOWS:
        if flow.relative_model_dir.endswith("/" + tail):
            return flow
    return None
