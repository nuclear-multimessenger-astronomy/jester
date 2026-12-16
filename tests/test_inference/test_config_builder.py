"""Tests for the files written by the configuration builder of the documentation."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).parents[2]
BUILDER_CORE = REPO_ROOT / "docs/_static/config_builder/builder_core.js"
COLAB_NOTEBOOK = REPO_ROOT / "docs/config_builder/jester_colab.ipynb"

needs_node = pytest.mark.skipif(
    shutil.which("node") is None, reason="node is needed to run builder_core.js"
)


def format_string(value: str) -> str:
    """Return the YAML scalar that the builder writes for a string."""
    script = (
        "const [path, value] = process.argv.slice(1);"
        "process.stdout.write(require(path).formatScalar(value, 'str'));"
    )
    result = subprocess.run(
        ["node", "-e", script, "--", str(BUILDER_CORE), value],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


@needs_node
@pytest.mark.parametrize(
    "value",
    [
        # Dates and numbers in every notation that YAML 1.1 resolves
        "2026-12-12",
        "0x10",
        "-0x10",
        "0b11",
        "010",
        "123",
        "1_000",
        "-1.5",
        "1e5",
        "1.0e+5",
        "12:30",
        ".5",
        ".inf",
        ".nan",
        # Booleans, null and YAML syntax
        "true",
        "No",
        "null",
        "~",
        "",
        "=",
        "<<",
        "- a",
        "a: b",
        "a #b",
        'say "hi"',
        # Ordinary values
        "./outdir/",
        "../runs/2026-12-12",
        "/data/run_1",
        "2026-12-12_run",
        ".hidden",
        "smc-rw",
    ],
)
def test_string_survives_yaml_round_trip(value: str) -> None:
    assert yaml.safe_load(f"key: {format_string(value)}") == {"key": value}


@needs_node
@pytest.mark.parametrize(
    "value", ["./outdir/", "../runs/a", "/data/run_1", "outdir", "smc-rw", "_tmp"]
)
def test_ordinary_strings_stay_unquoted(value: str) -> None:
    assert format_string(value) == value


@pytest.mark.parametrize("absolute", [False, True])
def test_colab_results_cell_follows_pasted_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, absolute: bool
) -> None:
    """The results cell lists the output_dir of the config.yaml that was run."""
    pytest.importorskip("IPython")
    cells = json.loads(COLAB_NOTEBOOK.read_text())["cells"]
    results_cell = "".join(cells[-1]["source"])

    outdir = tmp_path / "my_results"
    outdir.mkdir()
    configured = str(outdir) if absolute else "./my_results/"
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump({"sampler": {"type": "smc-rw", "output_dir": configured}})
    )
    monkeypatch.chdir(tmp_path)

    namespace = {"os": os, "RUN_DIR": str(tmp_path)}
    exec(results_cell, namespace)
    assert Path(namespace["OUTDIR"]) == outdir


@pytest.fixture(scope="module")
def builder_data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The builder_data.js that the docs build generates from the schemas."""
    sys.path.insert(0, str(REPO_ROOT / "docs/config_builder"))
    try:
        from generate_builder_data import write_builder_data
    finally:
        sys.path.pop(0)
    return write_builder_data(tmp_path_factory.mktemp("builder") / "builder_data.js")


def run_builder(builder_data: Path, edit: str) -> dict:
    """Files, citations, warnings and tabs after the JavaScript ``edit`` of the state ``s``."""
    script = f"""
        const [corePath, dataPath] = process.argv.slice(1);
        const core = require(corePath), data = require(dataPath);
        const s = core.defaultState(data);
        {edit}
        process.stdout.write(JSON.stringify({{
          config: core.buildConfigYaml(s, data),
          citations: core.buildCitations(s, data),
          warnings: core.validate(s, data),
          files: core.buildFiles(s, data),
          tabs: Object.entries(core.buildTabs(s, data)),
        }}));
    """
    result = subprocess.run(
        ["node", "-e", script, "--", str(BUILDER_CORE), str(builder_data)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


CHIEFT_DIR = "jesterTOV/inference/data/chiEFT/2402.04172"


@needs_node
@pytest.mark.parametrize(
    "edit",
    [
        "",
        "Object.assign(s, core.applyPreset(data, 'multimessenger'));",
        "s.eos.type = 'spectral'; s.likelihoods.chieft.enabled = false;",
        "s.likelihoods.radio.pulsars[1].mass_mean = 2.14;",
        "s.likelihoods.radio.pulsars[0].mass_std = 0.02;",
        "s.likelihoods.radio.pulsars.push({name: 'J9999+0000', mass_mean: 1.4, mass_std: 0.1});",
        f"Object.assign(s.likelihoods.chieft.values, {{low_filename: '{CHIEFT_DIR}/low.dat', high_filename: '{CHIEFT_DIR}/high.dat'}});",
        f"Object.assign(s.likelihoods.chieft.values, {{low_filename: '/custom/{CHIEFT_DIR}/low.dat', high_filename: '/custom/{CHIEFT_DIR}/high.dat'}});",
    ],
)
def test_builder_cites_the_same_papers_as_jester(
    builder_data: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    from jesterTOV.inference.citations import collect_citations, format_bibtex
    from jesterTOV.inference.config.schema import InferenceConfig

    monkeypatch.chdir(REPO_ROOT)
    built = run_builder(builder_data, edit)
    config = InferenceConfig.model_validate(yaml.safe_load(built["config"]))
    assert built["citations"] == format_bibtex(collect_citations(config))


@needs_node
@pytest.mark.parametrize(
    "eos, supported",
    [
        ("metamodel", False),
        ("metamodel_cse", True),
        ("metamodel_peak_cse", True),
        ("spectral", False),
    ],
)
def test_builder_warns_about_chieft_without_a_break_density(
    builder_data: Path, eos: str, supported: bool
) -> None:
    warnings = run_builder(builder_data, f"s.eos.type = '{eos}';")["warnings"]
    assert any("chieft" in w for w in warnings) is not supported


@needs_node
@pytest.mark.parametrize("mock_data", [False, True])
def test_notebook_cell_tab_writes_the_run_files(
    builder_data: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mock_data: bool,
) -> None:
    """The third tab is a cell that writes exactly the files of the run."""
    enable = "s.likelihoods.mock_mr.enabled = true;" if mock_data else ""
    built = run_builder(builder_data, enable)
    names = [name for name, _ in built["tabs"]]
    assert names[:3] == ["config.yaml", "prior.prior", "Notebook cell"]
    assert names[-1] == "references.bib"
    assert len(built["files"]) == (3 if mock_data else 2)

    cell = dict(built["tabs"])["Notebook cell"]
    run_dir_line = next(x for x in cell.splitlines() if x.startswith("RUN_DIR = "))
    monkeypatch.chdir(tmp_path)  # restores the directory that the cell changes
    exec(cell.replace(run_dir_line, f"RUN_DIR = {str(tmp_path / 'run')!r}"), {})
    written = {p.name: p.read_text() for p in (tmp_path / "run").iterdir()}
    assert written == built["files"]
