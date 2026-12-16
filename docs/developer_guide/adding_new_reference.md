# Adding a new reference to jester

`jester_citations config.yaml` and the `references.bib` tab of the {ref}`configuration builder <config-builder>` list the papers that a configuration should cite.
Both read the same registry, so a new reference only has to be added in one place.
Below, we explain how to do this.

## Step 1: Add the reference to the registry

The registry is `CITATIONS` in `jesterTOV/inference/citations/registry.py`.
It maps each *component* of a configuration, such as `eos:metamodel_cse`, `crust:DH`, `radio:J0740+6620` or `sampler:smc-rw`, to the papers it should cite.
Each paper is a `Reference` with its INSPIRE-HEP key and a short reason, which is written above the entry in the BibTeX output:

```python
"crust:BPS": (
    Reference("Baym:1971pw", "BPS crust (Baym, Pethick and Sutherland)"),
),
```

Use the INSPIRE-HEP key of the paper (the `texkey` shown under "cite" on its INSPIRE-HEP page).
For a paper or code that is not on INSPIRE-HEP, add its BibTeX to `MANUAL_BIBTEX` in `fetch_references.py` instead, under a key of your choice.

Two kinds of data are registered elsewhere, and their references follow from there.
A NICER analysis is a `NICERAnalysis` in `jesterTOV/inference/data/nicer_analyses.py`, with the INSPIRE-HEP key of its paper and its Zenodo record.
A GW flow is a `GWFlow` in `jesterTOV/inference/data/gw_flows.py`, with the INSPIRE-HEP key of the paper that released its posterior samples.
If no other flow uses that paper yet, also add its key and the reason for citing it to `_GW_SAMPLE_REASONS` in `registry.py`, otherwise the registry cannot be imported.

A radio pulsar needs one more entry: `RADIO_MEASUREMENTS` in `registry.py` holds the mass that the cited papers report.
A configuration with another mass for the same pulsar gets a note instead of these papers.

## Step 2: Fetch the BibTeX

The BibTeX of every key lives in `jesterTOV/inference/citations/references.bib`, so that jester never goes online for citations.
After changing the registry, regenerate this file and commit it:

```bash
uv run python -m jesterTOV.inference.citations.fetch_references
```

The script fails if INSPIRE-HEP does not know a key, which catches typos.

## Step 3: Match a new component (only if needed)

If the reference belongs to an existing component, nothing else is needed.
A new kind of component, for instance a new likelihood type, also has to be recognized in the configuration.
This happens in `config_components` in `jesterTOV/inference/citations/match.py` and, for the configuration builder, in `citationComponents` in `docs/_static/config_builder/builder_core.js`.
Keep the two in step, since the builder should give the same BibTeX as `jester_citations`.

## Step 4: Test

The tests in `tests/test_inference/test_citations.py` check that every key in the registry has a BibTeX entry.
Add a test that a configuration with the new component cites the new key:

```bash
uv run pytest tests/test_inference/test_citations.py
```

If you spot a missing or wrong reference but do not want to add it yourself, please [open an issue](https://github.com/nuclear-multimessenger-astronomy/jester/issues/new?template=missing_reference.yml) instead.
