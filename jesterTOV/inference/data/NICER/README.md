# NICER data

The NICER mass-radius posteriors used by JESTER are no longer stored in this
directory. Each supported analysis has one directory with its training samples
and its trained normalizing flow:

```
jesterTOV/inference/flows/models/nicer/<pulsar>/<first author>/
    samples.npz        # headline M-R posterior samples (training data)
    config.yaml        # flow training configuration
    flow_weights.eqx   # trained flow
    flow_kwargs.json
    metadata.json
    figures/
```

The analyses, their Zenodo files and the headline values quoted in each paper
are listed in `jesterTOV/inference/data/nicer_analyses.py`. The documentation
page on the NICER likelihood shows them as tables with copyable flow paths.

## Reproducing the samples and flows

```bash
uv run python jesterTOV/inference/data/NICER/download_nicer.py
```

The script downloads one Zenodo file per analysis into `zenodo_data/<record>/`
(gitignored), extracts the headline samples, converts weighted samples into an
equal-weight posterior, and writes `samples.npz` and `config.yaml`. Set
`TRAIN_FLOWS = True` at the top of the script to train the flows as well, or
train one flow with

```bash
uv run train_jester_flow jesterTOV/inference/flows/models/nicer/j0437/stammler/config.yaml
```

Most downloads are a few MB. For Vinciguerra et al. (J0030, 6.9 GB) and Riley
et al. 2021 (J0740, 8 GB) the headline samples are only available inside a
large archive.

## Notes on the data releases

- **Riley et al. 2021 (J0740).** The headline posterior is `run10` (40k live
  points) inside `A_NICER_VIEW_OF_PSR_J0740+6620.tar.gz`. The separately
  uploaded `STU_NICERxXMM_FIH_run11.tar.gz` is a later 4k live-point run with a
  corrected XMM background prior and gives a lower radius (12.22 km instead of
  12.39 km), so it is not used.
- **Miller et al. 2026 (J0437).** The paper quotes its `emcee` follow-up run.
  The Zenodo samples of the same model give a slightly broader radius posterior
  (14.12, 68% range 11.90-15.48 km, against 13.89, 11.82-15.14 km in the paper).
- **Maryland `*_RM.txt` files** contain the radius and mass columns of the
  corresponding `*_full.txt` files; they are not a different prior. Files with a
  third column hold weighted samples and are importance-resampled.
- **Vinciguerra et al. 2024 (J0030).** The paper names no single headline. We
  use PDT-U with NICER and XMM-Newton, the model preferred by the evidence.

PSR J2124-3358 (González-Caniulef et al. 2026) has no public samples yet, and
the PSR J1231-1411 samples (Salmi et al. 2024) are probably not suitable for
equation-of-state inference, so neither is included.
