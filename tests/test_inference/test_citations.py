"""Tests for matching a jester configuration to the papers it should cite."""

import copy
import re

import pytest

from jesterTOV.inference.citations import (
    CITATIONS,
    JESTER_KEY,
    collect_citations,
    format_bibtex,
    load_references,
)
from jesterTOV.inference.citations.cli import main as citations_cli
from jesterTOV.inference.config.schema import InferenceConfig
from jesterTOV.inference.data.nicer_analyses import NICER_ANALYSES

# The default configuration of the configuration builder.
BASE_CONFIG = {
    "seed": 43,
    "eos": {"type": "metamodel_cse", "crust_name": "DH", "nb_CSE": 8},
    "tov": {"type": "gr"},
    "prior": {"specification_file": "prior.prior"},
    "likelihoods": [
        {"type": "constraints_eos", "enabled": True},
        {"type": "chieft", "enabled": True},
        {
            "type": "radio",
            "enabled": True,
            "pulsars": [
                {"name": "J1614-2230", "mass_mean": 1.937, "mass_std": 0.014},
                {"name": "J0740+6620", "mass_mean": 2.08, "mass_std": 0.07},
            ],
        },
    ],
    "sampler": {"type": "smc-rw"},
}

EXPECTED_DEFAULT_KEYS = [
    # jester and the software it is built on
    "Wouters:2025zju",
    "frostig2018compiling",
    "kidger2021on",
    # metamodel
    "Margueron:2017eqc",
    "Margueron:2017lup",
    "Somasundaram:2020chb",
    "Grams:2021lzx",
    # CSE
    "Tews:2018iwm",
    "Koehn:2024set",
    # DH crust
    "Douchin:2001sv",
    # GR TOV and tidal deformability
    "Tolman:1939jz",
    "Oppenheimer:1939ne",
    "Hinderer:2007mb",
    "Flanagan:2007ix",
    "Hinderer:2009ca",
    "Damour:2009vw",
    # chiEFT band (Koehn:2024set was already cited for the CSE)
    "Tews:2018kmu",
    # radio pulsars
    "Demorest:2010bx",
    "Shamohammadi:2022ttx",
    "NANOGrav:2019jur",
    "Fonseca:2021wxt",
    # sampler
    "Cabezas:2024blackjax",
]


def make_config(**changes) -> InferenceConfig:
    raw = copy.deepcopy(BASE_CONFIG)
    raw.update(changes)
    return InferenceConfig.model_validate(raw)


def keys_of(config: InferenceConfig) -> list[str]:
    return [entry.key for entry in collect_citations(config).entries]


def reasons_of(config: InferenceConfig, key: str) -> list[str]:
    for entry in collect_citations(config).entries:
        if entry.key == key:
            return entry.reasons
    raise KeyError(key)


def test_default_builder_config_gives_the_expected_keys_in_order():
    assert keys_of(make_config()) == EXPECTED_DEFAULT_KEYS


def test_the_jester_paper_is_always_cited_first():
    minimal = make_config(
        eos={"type": "spectral"},
        likelihoods=[{"type": "zero", "enabled": True}],
    )
    assert keys_of(minimal)[:3] == [JESTER_KEY, "frostig2018compiling", "kidger2021on"]
    assert JESTER_KEY == "Wouters:2025zju"
    assert keys_of(make_config())[0] == JESTER_KEY


def test_a_paper_cited_for_two_reasons_appears_once_with_both():
    keys = keys_of(make_config())
    assert keys.count("Koehn:2024set") == 1
    reasons = reasons_of(make_config(), "Koehn:2024set")
    assert len(reasons) == 2
    assert any("CSE" in r for r in reasons)
    assert any("chiEFT" in r for r in reasons)


def test_the_cse_cites_tews_2018iwm_and_the_chieft_band_tews_2018kmu():
    assert "speed-of-sound extension" in reasons_of(make_config(), "Tews:2018iwm")[0]
    assert reasons_of(make_config(), "Tews:2018kmu") == [
        "chiEFT calculations behind the default pressure band"
    ]


def test_spectral_eos_cites_lindblom_and_no_metamodel():
    keys = keys_of(make_config(eos={"type": "spectral"}))
    assert "Lindblom:2010bb" in keys
    assert "Margueron:2017eqc" not in keys


def test_peak_cse_cites_greif_and_the_peakcse_paper():
    keys = keys_of(make_config(eos={"type": "metamodel_peak_cse"}))
    assert {"Greif:2018njt", "Pang:2025fes", "Margueron:2017eqc"} <= set(keys)
    assert "Tews:2018kmu" in keys  # still cited for the chiEFT band


@pytest.mark.parametrize(
    "crust, key",
    [
        ("DH", "Douchin:2001sv"),
        ("SLy", "Douchin:2001sv"),
        ("BPS", "Baym:1971pw"),
        ("GMRS_BSK14", "Grams:2021lzx"),
        ("MVCD_D1M", "Mondal:2020cgu"),
    ],
)
def test_each_crust_family_cites_its_paper(crust, key):
    config = make_config(eos={"type": "spectral", "crust_name": crust})
    assert key in keys_of(config)


def test_anisotropy_cites_the_models_and_the_jester_anisotropy_paper():
    keys = keys_of(make_config(tov={"type": "anisotropy"}))
    for key in [
        "Tolman:1939jz",
        "Pang:2025fes",
        "Bowers:1974tgi",
        "Horvat:2010xf",
        "Cosenza:1981myi",
    ]:
        assert key in keys, key


def test_nicer_analyses_cite_their_own_paper():
    config = make_config(
        likelihoods=[
            {
                "type": "nicer",
                "enabled": True,
                "pulsars": [
                    {
                        "name": "J0437",
                        "amsterdam_model_dir": "jesterTOV/inference/flows/models/nicer/j0437/stammler",
                        "maryland_model_dir": "jesterTOV/inference/flows/models/nicer/j0437/miller/",
                    }
                ],
            }
        ]
    )
    keys = keys_of(config)
    assert "Stammler:2026xaq" in keys
    assert "Miller:2025qfq" in keys
    assert "ward2023flowjax" in keys
    reason = reasons_of(config, "Stammler:2026xaq")[0]
    assert "J0437-4715" in reason and "Amsterdam" in reason
    data_reason = reasons_of(config, "NICER_posterior_samples_Zenodo_J0437_Stammler")[0]
    assert "data release" in data_reason and "J0437-4715" in data_reason


def test_every_nicer_analysis_is_in_the_registry():
    for analysis in NICER_ANALYSES:
        refs = CITATIONS[f"nicer:{analysis.key}"]
        psr = analysis.psr_name[:5]
        author = analysis.author.capitalize()
        assert [r.key for r in refs] == [
            analysis.inspire_texkey,
            f"NICER_posterior_samples_Zenodo_{psr}_{author}",
        ]


def test_gw_preset_events_cite_the_discovery_and_the_samples():
    gw = {
        "type": "gw",
        "enabled": True,
        "events": [{"name": "GW170817"}, {"name": "GW190425"}],
    }
    keys = keys_of(make_config(likelihoods=[gw]))
    for key in [
        "LIGOScientific:2017vwq",
        "LIGOScientific:2018hze",
        "LIGOScientific:2018mvr",
        "LIGOScientific:2020aai",
        "ward2023flowjax",
    ]:
        assert key in keys, key


def test_a_custom_gw_flow_gives_a_note_instead_of_the_preset_papers():
    gw = {
        "type": "gw",
        "enabled": True,
        "events": [{"name": "GW170817", "nf_model_dir": "/my/own/flow"}],
    }
    report = collect_citations(make_config(likelihoods=[gw]))
    assert "LIGOScientific:2018mvr" not in [e.key for e in report.entries]
    assert any("GW170817" in note for note in report.notes)


def _gw(*events):
    return {"type": "gw", "enabled": True, "events": list(events)}


XP_NRTV3_KEYS = ["Wouters:2025csq", "Colleoni:2023ple", "Abac:2023ujg"]


def test_the_default_gw170817_flow_cites_gwtc1_and_not_the_reanalysis():
    keys = keys_of(make_config(likelihoods=[_gw({"name": "GW170817"})]))
    assert "LIGOScientific:2018mvr" in keys
    for key in XP_NRTV3_KEYS:
        assert key not in keys, key


@pytest.mark.parametrize("event", ["GW170817", "GW190425"])
@pytest.mark.parametrize("absolute", [False, True])
def test_the_xp_nrtv3_flow_cites_the_reanalysis_and_its_waveform(event, absolute):
    from jesterTOV.inference.data.repo_paths import REPO_ROOT

    model_dir = f"jesterTOV/inference/flows/models/gw_maf/{event.lower()}/{event.lower()}_xp_nrtv3"
    if absolute:
        model_dir = str(REPO_ROOT / model_dir)
    report = collect_citations(
        make_config(likelihoods=[_gw({"name": event, "nf_model_dir": model_dir})])
    )
    keys = [e.key for e in report.entries]
    for key in XP_NRTV3_KEYS:
        assert key in keys, key
    # The discovery paper is still cited, the LVK samples are not.
    discovery = {
        "GW170817": "LIGOScientific:2017vwq",
        "GW190425": "LIGOScientific:2020aai",
    }
    assert discovery[event] in keys
    assert "LIGOScientific:2018mvr" not in keys
    assert report.notes == []


def test_a_gwtc2p1_flow_of_gw190425_cites_gwtc2p1():
    model_dir = "jesterTOV/inference/flows/models/gw_maf/gw190425/gw190425_gwtc2p1_mixed_cosmo_imrphenompv2_nrtidal_lowspin"
    keys = keys_of(
        make_config(likelihoods=[_gw({"name": "GW190425", "nf_model_dir": model_dir})])
    )
    assert "LIGOScientific:2021usb" in keys


def test_every_shipped_gw_flow_is_registered_and_cited():
    from jesterTOV.inference.data.gw_flows import GW_FLOWS
    from jesterTOV.inference.data.repo_paths import REPO_ROOT

    on_disk = {
        str(p.relative_to(REPO_ROOT))
        for p in (REPO_ROOT / "jesterTOV/inference/flows/models/gw_maf").glob("*/*")
        if (p / "flow_weights.eqx").exists()
    }
    registered = {flow.relative_model_dir for flow in GW_FLOWS}
    assert registered == on_disk
    for flow in GW_FLOWS:
        assert f"gw:{flow.event}/{flow.name}" in CITATIONS, flow.name


def test_each_gw_event_has_exactly_one_default_flow_matching_the_factory():
    from jesterTOV.inference.data.gw_flows import GW_FLOWS
    from jesterTOV.inference.likelihoods.factory import GW_EVENT_PRESETS

    # Count before building the dictionary, which would hide a second default.
    default_events = [f.event for f in GW_FLOWS if f.default]
    assert sorted(default_events) == sorted({f.event for f in GW_FLOWS})
    defaults = {f.event: f for f in GW_FLOWS if f.default}
    for event, flow in defaults.items():
        assert GW_EVENT_PRESETS[event].endswith(flow.name)


def test_a_repo_relative_gw_flow_path_resolves_from_any_directory(
    tmp_path, monkeypatch
):
    from jesterTOV.inference.config.schemas.likelihoods import GWEventConfig
    from jesterTOV.inference.likelihoods.factory import get_gw_model_dir

    monkeypatch.chdir(tmp_path)
    event = GWEventConfig(
        name="GW170817",
        nf_model_dir="jesterTOV/inference/flows/models/gw_maf/gw170817/gw170817_xp_nrtv3",
    )
    resolved = get_gw_model_dir(event)
    assert resolved.endswith("gw170817/gw170817_xp_nrtv3")
    assert (tmp_path / "jesterTOV").exists() is False
    import os

    assert os.path.isdir(resolved)


def test_an_unknown_radio_pulsar_gives_a_note():
    radio = {
        "type": "radio",
        "enabled": True,
        "pulsars": [{"name": "J9999+0000", "mass_mean": 1.4, "mass_std": 0.1}],
    }
    report = collect_citations(make_config(likelihoods=[radio]))
    assert any("J9999+0000" in note for note in report.notes)


def test_a_custom_chieft_band_cites_the_likelihood_but_not_the_default_band():
    chieft = {
        "type": "chieft",
        "enabled": True,
        "low_filename": "my_low.dat",
        "high_filename": "my_high.dat",
    }
    report = collect_citations(
        make_config(eos={"type": "spectral"}, likelihoods=[chieft])
    )
    keys = [e.key for e in report.entries]
    assert "Koehn:2024set" in keys
    assert "Tews:2018kmu" not in keys
    assert any("chiEFT" in note for note in report.notes)


def test_the_default_chieft_files_count_as_the_default_band():
    chieft = {
        "type": "chieft",
        "enabled": True,
        "low_filename": "jesterTOV/inference/data/chiEFT/2402.04172/low.dat",
        "high_filename": "jesterTOV/inference/data/chiEFT/2402.04172/high.dat",
    }
    report = collect_citations(
        make_config(eos={"type": "spectral"}, likelihoods=[chieft])
    )
    assert "Tews:2018kmu" in [e.key for e in report.entries]
    assert report.notes == []


def _radio(name, mass_mean, mass_std):
    pulsar = {"name": name, "mass_mean": mass_mean, "mass_std": mass_std}
    return {"type": "radio", "enabled": True, "pulsars": [pulsar]}


@pytest.mark.parametrize(
    "name, mass_mean, mass_std, key",
    [
        ("J1614-2230", 1.937, 0.014, "Shamohammadi:2022ttx"),
        ("J0740+6620", 2.08, 0.07, "Fonseca:2021wxt"),
    ],
)
def test_a_radio_paper_is_cited_only_for_its_own_measurement(
    name, mass_mean, mass_std, key
):
    report = collect_citations(
        make_config(likelihoods=[_radio(name, mass_mean, mass_std)])
    )
    assert key in [e.key for e in report.entries]
    assert report.notes == []

    for other in [(mass_mean - 0.2, mass_std), (mass_mean, 2 * mass_std)]:
        report = collect_citations(make_config(likelihoods=[_radio(name, *other)]))
        assert key not in [e.key for e in report.entries]
        assert len(report.notes) == 1 and name in report.notes[0]


def test_every_registered_radio_pulsar_has_a_measurement():
    from jesterTOV.inference.citations.registry import RADIO_MEASUREMENTS

    pulsars = {c.removeprefix("radio:") for c in CITATIONS if c.startswith("radio:")}
    assert pulsars == set(RADIO_MEASUREMENTS)


def test_a_custom_flow_named_like_a_shipped_one_gives_a_note(tmp_path):
    nicer_dir = tmp_path / "j0437" / "stammler"
    gw_dir = tmp_path / "gw170817" / "gw170817_xp_nrtv3"
    nicer_dir.mkdir(parents=True)
    gw_dir.mkdir(parents=True)
    nicer = {
        "type": "nicer",
        "enabled": True,
        "pulsars": [{"name": "J0437", "amsterdam_model_dir": str(nicer_dir)}],
    }
    gw = _gw({"name": "GW170817", "nf_model_dir": str(gw_dir)})
    report = collect_citations(make_config(likelihoods=[nicer, gw]))
    keys = [e.key for e in report.entries]
    assert "Stammler:2026xaq" not in keys
    assert "Wouters:2025csq" not in keys
    assert len(report.notes) == 2


def test_shipped_flows_are_recognized_from_any_directory(tmp_path, monkeypatch):
    from jesterTOV.inference.data.gw_flows import GW_FLOWS, find_gw_flow

    monkeypatch.chdir(tmp_path)
    for flow in GW_FLOWS:
        assert find_gw_flow(flow.relative_model_dir) == flow
    for analysis in NICER_ANALYSES:
        for model_dir in (analysis.relative_model_dir, str(analysis.model_dir)):
            pulsar = {"name": "J0000", "amsterdam_model_dir": model_dir}
            nicer = {"type": "nicer", "enabled": True, "pulsars": [pulsar]}
            report = collect_citations(make_config(likelihoods=[nicer]))
            assert analysis.inspire_texkey in [e.key for e in report.entries]
            assert report.notes == []


def test_the_chieft_band_is_identified_by_file_and_not_by_name(tmp_path, monkeypatch):
    from jesterTOV.inference.data.repo_paths import REPO_ROOT

    def notes(low, high):
        chieft = {
            "type": "chieft",
            "enabled": True,
            "low_filename": str(low),
            "high_filename": str(high),
        }
        return collect_citations(make_config(likelihoods=[chieft])).notes

    custom = tmp_path / "data/chiEFT/2402.04172"
    custom.mkdir(parents=True)
    assert len(notes(custom / "low.dat", custom / "high.dat")) == 1

    shipped = REPO_ROOT / "jesterTOV/inference/data/chiEFT/2402.04172"
    assert notes(shipped / "low.dat", shipped / "high.dat") == []
    monkeypatch.chdir(shipped)
    assert notes("low.dat", "high.dat") == []


def test_disabled_likelihoods_are_not_cited():
    likelihoods = copy.deepcopy(BASE_CONFIG["likelihoods"])
    likelihoods[2]["enabled"] = False
    assert "Fonseca:2021wxt" not in keys_of(make_config(likelihoods=likelihoods))


def test_nested_sampling_cites_skilling_and_the_acceptance_walk():
    keys = keys_of(make_config(sampler={"type": "blackjax-ns-aw"}))
    assert {"Cabezas:2024blackjax", "Skilling:2006gxv", "Prathaban:2025qgg"} <= set(
        keys
    )


def test_every_registered_key_has_a_bibtex_entry_with_that_key():
    references = load_references()
    for component, refs in CITATIONS.items():
        for ref in refs:
            assert ref.key in references, f"{component}: {ref.key}"
            assert re.match(
                r"@\w+\{" + re.escape(ref.key) + ",", references[ref.key]
            ), ref.key


def test_bibtex_output_comments_every_entry_with_its_reasons():
    text = format_bibtex(collect_citations(make_config()))
    entries = re.findall(r"((?:% JESTER CITATION: .*\n)+)@\w+\{([^,]+),", text)
    assert [key for _, key in entries] == EXPECTED_DEFAULT_KEYS
    comment, key = entries[0]
    assert key == "Wouters:2025zju"
    assert "jester" in comment
    # Two reasons, two comment lines.
    koehn = dict((k, c) for c, k in entries)["Koehn:2024set"]
    assert koehn.count("% JESTER CITATION:") == 2


def test_bibtex_output_lists_notes_at_the_top():
    radio = {
        "type": "radio",
        "enabled": True,
        "pulsars": [{"name": "J9999+0000", "mass_mean": 1.4, "mass_std": 0.1}],
    }
    text = format_bibtex(collect_citations(make_config(likelihoods=[radio])))
    first_entry = text.index("@")
    assert "% JESTER NOTE:" in text[:first_entry]
    assert "J9999+0000" in text[:first_entry]


def test_cli_writes_the_bibtex_of_a_config_file(tmp_path):
    import yaml

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(BASE_CONFIG))
    (tmp_path / "prior.prior").write_text("")
    out = tmp_path / "citations.bib"
    assert citations_cli([str(config_path), "--output", str(out)]) == 0
    text = out.read_text()
    assert text == format_bibtex(collect_citations(make_config()))
