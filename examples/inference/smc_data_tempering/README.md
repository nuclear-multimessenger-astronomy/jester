# Data-tempering SMC - Example Configurations

These examples show the data-tempering SMC sampler (`type: "smc-pp"`), introduced in
[Wouters et al. (2026)](https://arxiv.org/abs/2610.07975) and described in the documentation page
"Data tempering (smc-pp)". All three use the metamodel + CSE EOS and the same prior as the other examples.

- **`radio/`** - The masses of PSR J1614-2230 and PSR J0740+6620 (`smc-rw`).
- **`radio_mock_mr/`** - Radio timing plus 100 mock mass-radius observations of a fiducial EOS, sampled jointly
  with likelihood tempering (`smc-rw`).
- **`radio_mock_mr_pp/`** - The same likelihoods with `smc-pp`, starting from the radio posterior: the particles are
  resampled from `radio/outdir/results.h5` (`warm_start_from`, so run `radio/` first), and all 100 mock likelihoods
  are added at once in one likelihood-tempering run (`add_events: all_at_once`). Its posterior should agree with `radio_mock_mr/`. With
  `add_events: one_by_one`, the observations are instead added one at a time and the particles are only moved when
  the effective sample size drops below `ess_threshold`.

## Mock data

The fiducial EOS (`injection_eos.npz`, parameters in `injection_parameters.json`) is the sample of the `radio/`
posterior whose M_TOV and R_1.4 are closest to the posterior medians. The 100 observations in
`mock_observations.json` have true masses uniform between 1 Msun and M_TOV - 0.1 Msun and the fiducial radii, with
Gaussian noise of 0.1 Msun and 0.5 km added to the observed means. `postprocessing.injection_eos_path` makes the
plots show the fiducial EOS. To make new mock data, run `radio/` and then

```bash
uv run python make_mock_data.py radio/outdir/results.h5
```

## Running

```bash
cd radio_mock_mr_pp
uv run run_jester_inference config.yaml
```

The mock-data runs are best run on a GPU.

All three configs set `compilation_cache_dir: ../jax_cache`, so compiled programs are stored in `jax_cache/` and
reused by later runs with the same settings. Delete the directory to start from a cold cache.
