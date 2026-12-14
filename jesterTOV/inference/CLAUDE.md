# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Important developer guidelines

- You do not know everything about samplers. Instead of just doing something that "seems right", please ask more information about samplers and best practices. We can provide src code. *Better to ask for help than to make wrong assumptions and write sloppy code!*
- **blackjax**: For this, the src code is available at `/Users/Woute029/Documents/Code/projects/jester_review/blackjax`: use this to understand how to properly use blackjax samplers and best practices!
- **Postprocessing plot functions**: Every `make_*` plot function call in `generate_all_plots` (in `postprocessing/postprocessing.py`) **must** be wrapped in a `try/except Exception` block that logs the error and continues. This ensures a missing LaTeX installation or any other rendering failure does not abort the entire postprocessing run. The pattern is:
  ```python
  try:
      make_my_plot(...)
  except Exception as e:
      logger.error(f"Failed to create my plot: {e}")
      logger.warning("Continuing with other plots...")
  ```

## Module Overview

The `jesterTOV/inference/` module provides Bayesian inference for constraining neutron star equation of state (EOS) parameters using multi-messenger observations. It implements a modular, configuration-driven architecture with Sequential Monte Carlo and nested sampling backends.

### Key Concepts

**Transforms**: Convert parameter spaces
- Sample transforms: Applied during sampling with Jacobian (bijective)
- Likelihood transforms: Applied before likelihood evaluation (N-to-M)
- JESTER uses single unified `JesterTransform` class: NEP → M-R-Λ via EOS + TOV
  - EOS classes know their required parameters
  - TOV solvers know their required parameters
  - Transform coordinates the full pipeline and validates parameters

**Priors**: Bilby-style Python syntax in `.prior` files
```python
K_sat = UniformPrior(150.0, 300.0, parameter_names=["K_sat"])
L_sym = UniformPrior(10.0, 200.0, parameter_names=["L_sym"])
```

**Samplers**: Four backends available (flowMC was removed in December 2026)
- `type: "smc-rw"` - Sequential Monte Carlo with Random Walk kernel (production ready, **DEFAULT**)
  - Gaussian Random Walk with sigma adaptation
  - Target ESS: 0.9, ~10-30 MCMC steps per tempering level
  - Optional `adaptive_step_size` targets a literal acceptance rate (`target_acceptance_rate`,
    default 0.234) instead of the fixed `random_walk_sigma` throughout; see
    "Adaptive step size (SMC-RW)" below
- `type: "smc-pp"` - Data-tempering SMC (IBIS + likelihood tempering, Wouters et al. 2026, arXiv:2610.07975)
  - `samplers/blackjax/smc/ibis.py` (`BlackJAXIBISSampler`); docs: `docs/overview/samplers/data_tempering.rst`
  - Exactly one likelihood is the *event source* (`EVENT_LIKELIHOOD_TYPES`: `StackedGWLikelihood`,
    `StackedConditionalGWLikelihood`, `StackedMockMassRadiusLikelihood`); all other likelihoods are the
    background. `split_event_and_background_likelihoods` raises otherwise.
  - An event source implements `event_names`, `evaluate`, `evaluate_per_event`, `evaluate_single_event(params, idx)`
    and `subset(names)`. To add a new event source, implement these and add the class to `EVENT_LIKELIHOOD_TYPES`.
  - Flow: SMC-RW on prior x background -> reweight with one event at a time -> when ESS < `ess_threshold`*N,
    run `_run_tempering` (from `smc/base.py`) from the current particles with logprior = prior + background +
    absorbed events (via `subset`) and loglikelihood = queued events -> `rejuvenate_particles` at the end.
  - `add_events: one_by_one` (default, the flow above) or `all_at_once` (no reweighting: one
    `_run_tempering` with all events from the background posterior; `_events_in_next_batch` dispatches).
  - `warm_start_from: results.h5` skips the initial SMC-RW run: particles resampled from that posterior
    (`warm_start_particles`, uses `*_full` arrays and weights), logZ starts from its logZ;
    `check_warm_start_config` requires no event block in the source and equal background likelihoods + eos
    (tov difference only warns). Path resolved relative to the config file in `config/parser.py`.
  - `save_intermediate_results` writes `outdir/substep_results/results_batch_NN.h5` after every update.
  - Examples: `examples/inference/smc_data_tempering/` (radio, radio + 100 mock M-R with smc-rw and with smc-pp)
- `type: "blackjax-ns-aw"` - Nested Sampling with Acceptance Walk (experimental)
  - For model comparison and evidence estimation
  - Needs additional testing/fixes
- `type: "eos-reweighting"` - Likelihood reweighting of a fixed set of tabulated EOS curves

### Changing Default Values for Likelihood Parameters

When a user asks to change a default value (e.g. `penalty_value`), update **all** of the following:

1. **`likelihoods/<name>.py`** — `__init__` signature default(s) and docstring(s)
2. **`config/schemas/likelihoods.py`** — `Field(default=...)` and any docstring YAML example
3. **`docs/inference/yaml_reference.md`** — update the relevant field entry by hand
4. **`examples/inference/**/config.yaml`** — remove or update the now-redundant explicit value
5. **`tests/test_inference/test_config.py`** — update any assertion on the old default

The factory (`likelihoods/factory.py`) passes `config.<field>` through, so no change needed there.

### GW likelihood batching (`StackedGWLikelihood`)

`create_combined_likelihood` builds the GW likelihoods through
`_create_gw_likelihoods` (`likelihoods/factory.py`):
- one event: a plain `GWLikelihood` (unchanged behaviour);
- several events whose flows share an architecture (`_flow_architecture_signature`
  in `likelihoods/gw.py`): one `StackedGWLikelihood`;
- several events with different architectures: one `GWLikelihood` per event, with a warning.

`StackedGWLikelihood` stacks the flow weights of all events (`eqx.partition` +
`jnp.stack`) and evaluates them with one `jax.lax.map` over events
(`event_batch_size`, default 1) wrapped around the usual map over mass samples
(`N_masses_batch_size`). A Python loop over per-event likelihoods is unrolled at
trace time, so compile time and memory under the particle vmap grow with the number
of events; the stacked version avoids that. Numerically it equals the sum of the
per-event `GWLikelihood`s for the same seed (tests: `TestStackedGWLikelihood` and
`TestCombinedLikelihoodFactory` in `tests/test_inference/test_likelihoods.py`).

**Batched flow evaluation:** for masked autoregressive flows with a rational-quadratic-spline transformer (all shipped
GW flows), `StackedGWLikelihood` evaluates each batch of `N_masses_batch_size` mass samples with one call to
`flows/batched.py::batched_log_prob` instead of flowjax's per-point `log_prob` under `lax.map` (`use_batched_flow`,
default: whenever `supports_batched_log_prob` accepts the flow). Intermediates are `[features, points]`, so the MLP is
plain `W @ H` GEMMs and the spline bin is found by counting knots and a one-hot sum (no searchsorted/gather). Same
log L to round-off (tests: `tests/test_inference/test_batched_flow.py`, against flowjax on every shipped flow); 1.7x
faster GW likelihood on a GV100 (5000 particles, float32, batch 100).

### Evaluations outside and inside the SMC loop

- `JesterSampler.evaluate_in_batches(samples, batch_size)` is one `jit(vmap)` of log prior + likelihood that also
  returns log L and the EOS outputs (`EOS_OUTPUT_KEYS`), on fixed-size padded batches so it compiles once. The startup
  check in `run_inference.py`, the initial log L of SMC particles, the final `get_log_prob` and the EOS outputs saved in
  the result (`add_eos_from_transform(precomputed=...)`) all use it, so they share one compilation.
- SMC-RW `cache_loglikelihood` (default True): each particle is `[parameters, log L]`. blackjax gets a log likelihood
  that reads the last coordinate, and the random-walk move (`random_walk.py::cached_mcmc_step_fn`, blackjax `build_rmh`)
  evaluates the true likelihood once per proposal and stores it there. Without it, blackjax's tempered SMC evaluates the
  likelihood in the ESS solver, the MCMC init and the reweighting as well (13 instead of 10 calls per step with 10 moves,
  and four copies of the likelihood in the compiled loop). Results are identical either way.
- Likelihood data as arguments (`mock_mr.data_as_arguments`, default false): `LikelihoodBase.data_arrays()` /
  `bind_data()` (no-op by default, forwarded by `CombinedLikelihood`), and `jester_sampler.jit_with_likelihood_data`,
  used for `_batch_eval` and the SMC `step_fn`. The data become arguments of the compiled programs instead of
  constants, so a new catalogue of the same size reuses the programs (also from the persistent cache in a new
  process): ~25 s of compilation saved per catalogue on the GV100. Pitfall: a likelihood `jax.jit` that already ran
  eagerly outside the boundary keeps its traced constants (values stay right, sharing is lost). smc-pp not wired.
  Tests: `tests/test_inference/test_likelihood_data_arguments.py`.
- SMC-RW independence moves (`independence_probability`, default 0 = old code path, `independence_dof` 5,
  `independence_scale` 1; `smc/independence.py`, `random_walk.py::_mixed_kernel`): with probability p a move draws
  from a multivariate Student-t fitted to the particles (in the update fn, as `ind_mean`/`ind_chol` kernel params)
  in logit coordinates of the uniform-prior box (`_prior_box`, infinite bounds for other priors), with the MH
  correction log q(x) - log q(x'); otherwise the usual RW step. One likelihood evaluation per move either way.
  Ported from gw-speed-limit's independence moves. Diagnostics: `refreshed_history` / `mean_refreshed` (fraction
  of particles that accepted an independence move in a tempering step) and `final_unique_fraction`, stored in the
  result. Tests: `tests/test_inference/test_smc_independence.py`.
- blackjax comes from PyPI (>= 1.7.1, needs jax >= 0.9). Its nested-sampling kernel passes one
  key and the whole state to the inner kernel, which picks its own start points
  (`nested_sampling/kernels/acceptance_walk_kernel.py::inner_kernel_wrapper`).

### Inference Documentation
- `docs/inference_index.md` - Navigation hub
- `docs/inference_quickstart.md` - Quick start guide
- `docs/inference.md` - Complete reference
- `docs/inference/yaml_reference.md` - Hand-maintained YAML reference

Full details in `jesterTOV/inference/CLAUDE.md`

---

## Architecture

### Testing inference locally

The example in `examples/inference/smc_random_walk/chiEFT` finishes in less than 1 minute: good for testing some changes locally for inference/postprocessing.

### Modular Structure

```
jesterTOV/inference/
├── config/              # YAML parsing and Pydantic validation
│   ├── schema.py        # Thin aggregator: InferenceConfig + re-exports
│   └── schemas/         # Domain-specific config sub-modules
│       ├── eos.py       #   BaseEOSConfig + concrete EOS configs
│       ├── tov.py       #   BaseTOVConfig + GRTOVConfig
│       ├── likelihoods.py #  All likelihood configs (incl. GWEventConfig)
│       └── samplers.py  #   All sampler configs
│   └── parser.py        # YAML loading
├── priors/              # Prior specification system
│   └── parser.py        # Parse .prior files (bilby-style Python format)
├── flows/               # Normalizing flow utilities for GW likelihoods
│   ├── bilby_extract.py # Extract GW posteriors from bilby HDF5 results (+ CLI)
│   ├── config.py        # FlowTrainingConfig Pydantic model
│   ├── train_flow.py    # Flow training entry point
│   ├── flow.py          # Flow model definition
│   ├── models/nicer/<pulsar>/<first author>/  # One NICER headline analysis each:
│   │                    #   samples.npz (training data) + config.yaml + trained flow
│   └── __init__.py      # Exports Flow, load_model, extract_gw_posterior_from_bilby
├── transforms/          # Unified transform system
│   ├── transform.py     # JesterTransform - single class for all EOS+TOV combinations
│   └── __init__.py      # Exports JesterTransform
├── likelihoods/         # Observational constraints
│   ├── gw.py            # Gravitational wave events (GW170817, GW190425)
│   ├── nicer.py         # X-ray timing (J0030, J0437, J0614, J0740, J1614)
│   ├── radio.py         # Radio pulsar timing (FIDUCEO/FIDUCEO2)
│   ├── chieft.py        # Chiral EFT low-density constraints
│   ├── rex.py           # PREX/CREX neutron skin experiments
│   ├── constraints.py   # Physical constraints (EOS/TOV/Gamma)
│   ├── combined.py      # CombinedLikelihood wrapper
│   └── factory.py       # Likelihood creation from config
├── data/                # Data loading and preprocessing
│   ├── __init__.py      # Data loading functions (NICER, GW posteriors, ChiEFT)
│   └── paths.py         # Path management and Zenodo caching
├── samplers/            # Sampler implementations
│   ├── __init__.py      # SAMPLER_REGISTRY + create_sampler
│   ├── jester_sampler.py  # Base JesterSampler + SamplerOutput
│   ├── eos_reweighting.py # EOS reweighting backend
│   └── blackjax/        # BlackJAX backends
│       ├── base.py      # BlackjaxSampler base class
│       ├── smc/         # Sequential Monte Carlo framework
│       │   ├── base.py  # BlackjaxSMCSampler
│       │   ├── random_walk.py  # SMC-RW (production ready)
│       │   ├── independence.py # Student-t independence proposals for SMC-RW
│       │   ├── ibis.py         # smc-pp: data tempering (BlackJAXIBISSampler)
│       │   ├── rejuvenation.py # final MCMC rejuvenation of smc-pp
│       │   └── persistent_inner_kernel_tuning.py  # update fn gets previous params
│       └── nested_sampling/
│           └── ns_aw.py # NS with Acceptance Walk (experimental)
├── base/                # Base classes (copied from Jim v0.2.0)
│   ├── likelihood.py    # LikelihoodBase ABC
│   ├── prior.py         # Prior, CombinePrior, UniformPrior
│   └── transform.py     # NtoMTransform, BijectiveTransform
├── run_inference.py     # Main entry point
└── cli.py               # Command-line interface
```

### Execution Flow

```
config.yaml + prior.prior
    ↓
parse_config() → InferenceConfig (Pydantic validated)
    ↓
parse_prior_file() → ParsedPrior(prior: CombinePrior, fixed_params: dict)
    ↓
JesterTransform.from_config(config.eos, config.tov)
  ├─ Instantiate EOS (MetaModel/MetaModelCSE/Spectral)
  └─ Instantiate TOV solver (GR/Anisotropy)
    ↓
Validate parameters
  ├─ Check all required EOS params in prior → raise error if missing
  └─ Check all required TOV params in prior → warn if unused
    ↓
prepare_gw_flows(config, outdir)   # no-op unless from_bilby_result events exist
  ├─ Extract NPZ from bilby HDF5 (jester_extract_gw_posterior_bilby)
  ├─ Train normalizing flow (FlowTrainingConfig + train_flow_from_config)
  ├─ Hash-based cache: skip training if flow unchanged (flow_config_hash.json)
  └─ Return updated config with resolved nf_model_dir for each event
    ↓
Load data (NICER, GW posteriors, ChiEFT, etc.)
  └─ Cache downloads from Zenodo
    ↓
create_likelihood() → CombinedLikelihood
  ├─ Individual likelihoods from factory
  └─ Equal weighting (1/N_likelihoods per likelihood)
    ↓
create_sampler() → Sampler from SAMPLER_REGISTRY
  ├─ BlackJAXSMCRandomWalkSampler (smc-rw)
  ├─ BlackJAXNSAWSampler (blackjax-ns-aw)
  └─ EOSReweightingSampler (eos-reweighting)
    ↓
sampler.sample(prng_key) → SamplerOutput
  ├─ samples: dict[str, Array]
  ├─ log_prob: Array
  └─ metadata: dict[str, Any] (ESS, weights, acceptance rates, etc.)
    ↓
InferenceResult.from_sampler() → HDF5 format
  ├─ posterior (parameters + derived EOS quantities)
  ├─ metadata (config + run statistics)
  └─ histories (diagnostics: log_prob, ESS, etc.)
    ↓
Save to outdir/{result_id}.h5
```

### EOS/TOV Architecture

**Key Design Principle**: Modular separation of concerns

1. **EOS Classes** (`jesterTOV/eos/`):
   - Base: `Interpolate_EOS_model` (abstract base class)
   - Available models:
     - `MetaModel_EOS_model` - Nuclear empirical parameters (9 NEPs)
       - Reference: Margueron et al. (PRD 103, 045803, 2021)
       - Required: E_sat, K_sat, Q_sat, Z_sat, E_sym, L_sym, K_sym, Q_sym, Z_sym
       - Crust options: BPS, DH, SLy
     - `MetaModel_with_CSE_EOS_model` - MetaModel + crust-core-saturation extension
       - Required: 9 NEPs + nbreak + nb_CSE grid parameters (typically 4-8)
     - `SpectralDecomposition_EOS_model` - Spectral representation
       - Reference: Lindblom 2010 (PRD 82, 103011)
       - Required: gamma_0, gamma_1, gamma_2, gamma_3
       - Uses 10-point Gauss-Legendre quadrature
   - Each implements:
     - `construct_eos(params: dict) -> EOSData` - Build EOS from parameters
     - `get_required_parameters() -> list[str]` - List parameter names

2. **TOV Solvers** (`jesterTOV/tov/`):
   - Base: `TOVSolverBase` (abstract base class)
   - Available solvers:
     - `GRTOVSolver` - General Relativity
       - Standard TOV equations, no additional parameters
       - Uses Dopri5 (Dormand-Prince 5th order)
     - `AnisotropyTOVSolver` - Beyond-GR modifications
       - Phenomenological sigma terms (Yagi & Yunes 2013)
       - Models: Bowers-Liang, Doneva-Yazadjiev, Herrera-Barreto, Post-Newtonian
       - Required: coupling constants (lambda_BL, lambda_DY, etc.)
     - `ScalarTensorTOVSolver` - Scalar-tensor gravity
       - Jordan frame (Brown 2023, ApJ 958 125)
       - Required: beta_ST, phi_c, nu_c
   - Each implements:
     - `solve(eos_data, pc, tov_params: dict) -> TOVSolution` - Single star
     - `construct_family(eos_data, ndat, min_nsat, tov_params: dict) -> FamilyData` - M-R-Λ family
     - `get_required_parameters() -> list[str]` - List additional parameters
   - Key features:
     - Uses Diffrax ODE solver with adaptive step size
     - Computes Love number k2 for tidal deformability
     - Parallelized via `jax.vmap()` over central pressures

3. **JAX Dataclasses** (`jesterTOV/tov/data_classes.py`):
   - All use NamedTuple for automatic JAX pytree compatibility
   - `EOSData` - EOS quantities (8 fields)
     - ns, ps, hs, es, dloge_dlogps, cs2, mu (optional), extra_constraints (optional)
   - `TOVSolution` - Single star solution
     - M (mass), R (radius), k2 (Love number)
   - `FamilyData` - M-R-Λ family curves
     - log10pcs, masses (M☉), radii (km), lambdas (dimensionless)

4. **JesterTransform** (`jesterTOV/inference/transforms/transform.py`):
   - Single unified class for all EOS+TOV combinations
   - Created via `JesterTransform.from_config(config)`
   - Coordinates: params → EOS.construct_eos() → TOV.construct_family() → observables
   - Validates: all required params are in prior (raises error if missing)
   - Logs warning: if prior contains unused parameters

**JAX Compatibility Requirements**:
- No Python `if` statements on traced values (use `jnp.where()`)
- No `float()` casts on traced arrays
- Dataclasses must be JAX pytrees (use NamedTuple, not @dataclass)

### Parameter Validation

**Automatic validation at transform setup** (in `run_inference.py`):

After creating `JesterTransform`, the code validates that all required parameters are present in the prior:

```python
transform = JesterTransform.from_config(config.eos, config.tov, ...)
required_params = set(transform.get_parameter_names())
prior_params = set(prior.parameter_names)

# Check for missing parameters
missing_params = required_params - prior_params
if missing_params:
    raise ValueError(
        f"Transform with EOS = {eos_name} and TOV = {tov_name} is missing "
        f"params = {sorted(missing_params)} from the prior file"
    )

# Warn about unused parameters
unused_params = prior_params - required_params
if unused_params:
    logger.warning(f"Prior contains unused parameters: {sorted(unused_params)}")
```

**Benefits**:
- Catch configuration errors before sampling starts (fail-fast)
- Clear error messages identifying which parameters are missing
- Helpful for debugging when switching between EOS types

**Tests**: See `tests/test_inference/test_transform_validation.py` for unit tests

### Sampler Architecture

**Base Class: JesterSampler** (`samplers/jester_sampler.py`)
- Handles parameter transforms (sample + likelihood)
- Manages posterior evaluation with Jacobian corrections
- Provides standardized `SamplerOutput` interface

**Sampler Registry:**
```python
SAMPLER_REGISTRY = {  # in samplers/__init__.py
    "blackjax-ns-aw": BlackJAXNSAWSampler,
    "smc-rw": BlackJAXSMCRandomWalkSampler,
    "smc-pp": BlackJAXIBISSampler,
    "eos-reweighting": EOSReweightingSampler,
}
```

**BlackJAX Sampler Hierarchy:**
```
JesterSampler (base)
    ├─ EOSReweightingSampler (eos_reweighting.py)
    └─ BlackjaxSampler (blackjax/base.py) - Shared transform logic
        ├─ BlackjaxSMCSampler (blackjax/smc/base.py) - SMC framework
        │   └─ BlackJAXSMCRandomWalkSampler (blackjax/smc/random_walk.py)
        ├─ BlackJAXIBISSampler (blackjax/smc/ibis.py) - smc-pp; holds an inner
        │   BlackJAXSMCRandomWalkSampler (composition) for _setup_mcmc_kernel/_run_tempering
        └─ BlackJAXNSAWSampler (blackjax/nested_sampling/ns_aw.py)
```

**SamplerOutput Structure:**
```python
class SamplerOutput:
    samples: dict[str, Array]        # Parameter samples (N_samples × N_params)
    log_prob: Array                  # Log probability (posterior for MCMC, likelihood for NS)
    metadata: dict[str, Any]         # Sampler-specific data
```

**Metadata Contents** (sampler-specific):
- **SMC samplers**: ESS (effective sample size), acceptance rates, weights, tempering schedule
- **Nested sampling**: evidence (log Z), evidence error, iteration counts

**Key Design Features:**
- Automatic transform application (prior → sampling space)
- Jacobian correction for bijective transforms
- JAX-compatible (JIT compilation, vmap, grad)
- Deterministic sampling via `jax.random.PRNGKey`

### Adaptive step size (SMC-RW)

`SMCRandomWalkSamplerConfig.adaptive_step_size` (default `False`) makes the random-walk proposal
scale adapt toward `target_acceptance_rate` (default 0.234, the Roberts-Rosenthal optimal-scaling
value for random-walk Metropolis) instead of using a fixed `random_walk_sigma` for the whole run.
Use it for high-SNR signals (e.g. ET), where the posterior narrows quickly during annealing and a
fixed sigma otherwise causes the acceptance rate to collapse.

**Why this needed a small custom wrapper, not just a BlackJAX config flag:** BlackJAX already
ships the exact update rule (`blackjax.smc.tuning.from_kernel_info.update_scale_from_acceptance_rate`,
the standard Robbins-Monro/Roberts-Rosenthal scheme), but the generic orchestrator jester uses,
`blackjax.smc.inner_kernel_tuning`, calls `mcmc_parameter_update_fn(key, state, info)` **without**
the previous step's parameter values — so a running scale can't persist across annealing steps
through that API alone. `samplers/blackjax/smc/persistent_inner_kernel_tuning.py` is a ~100-line,
jester-owned drop-in replacement that forwards the previous `parameter_override` into
`mcmc_parameter_update_fn` (new signature: `(key, previous_parameter_override, new_state, info)`),
enabling genuine recursive adaptation. `BlackjaxSMCSampler.sample()` (`smc/base.py`) uses this
wrapper for every SMC kernel (currently only RW).

Do not try to persist adaptation state in a mutated Python closure instead: under
`jax.lax.while_loop` tracing that is silently a no-op (this broke the step-size adaptation of the
removed SMC-NUTS kernel).

**Implementation notes** (`smc/random_walk.py`):
- `mcmc_step_fn` builds the proposal covariance as `(scale**2) * cov`, where `cov` is the usual
  sigma-scaled empirical covariance (unchanged, recomputed from particles every step) and `scale`
  is a per-particle multiplicative correction (`1.0` = no-op) that only exists when
  `adaptive_step_size=True`.
- `scale` has shape `(n_particles,)` (no leading singleton dim), so BlackJAX's shared-vs-unshared
  parameter dispatch (`blackjax.smc.from_mcmc.unshared_parameters_and_step_fn`: leading dim `1` ⇒
  shared/bound once, anything else ⇒ vmapped per particle) treats it as unshared and vmaps it
  automatically — no manual vmap needed in jester's own code. Because of this, `BlackjaxSMCSampler`
  no longer blanket-wraps `init_params` in `extend_params` itself; each `_setup_mcmc_kernel` is
  responsible for shaping its own returned `init_params` (random_walk.py extends `cov` only; a
  kernel whose parameters are all shared must call `extend_params` on its whole dict).
- Before annealing starts, `n_pretune_steps` (default 20) pilot Metropolis steps run on the initial
  prior particles targeting `logprior_fn` (valid since the tempered posterior at λ=0 is the prior),
  self-correcting a poorly-chosen `random_walk_sigma` before real sampling begins. Set to `0` to
  skip pretuning.
- A prototype demonstrating the mechanism (and that the plain BlackJAX API genuinely can't persist
  state this way) lives outside the package at `../../dev_scripts/adaptive_smc_prototype.py`.

## Configuration System

### YAML Configuration

Configuration files use YAML with Pydantic validation. See `examples/inference/*/config.yaml` for examples.

**Key sections:**
- `seed`: Random seed for reproducibility (JAX PRNGKey)
- `transform`: EOS transform configuration
  - `type`: EOS model (metamodel, metamodel_cse, spectral)
  - `nb_CSE`: Number of CSE parameters (only for metamodel_cse)
  - `type`: TOV solver type (gr, anisotropy, scalar_tensor)
  - Grid parameters: ndat, min_nsat, etc.
- `prior`: Path to `.prior` specification file (bilby-style Python)
- `likelihoods`: List of observational constraints (discriminated union)
  - Available types: gw, nicer, radio, chieft, rex, eos_constraints, tov_constraints, gamma_constraints, zero, mock_mr
  - Each likelihood has `enabled` flag and type-specific parameters
- `sampler`: Sampler configuration (discriminated union by type)
  - SMC-RW: n_particles, n_mcmc_steps, target_ess, random_walk_sigma, adaptive_step_size, etc.
  - smc-pp: add_events, warm_start_from, ess_threshold, n_final_rejuvenation_steps, particle_batch_size, save_intermediate_results, inner (SMC-RW settings)
  - NS-AW: n_live_points, max_samples, etc.
- `data_paths`: Override default data file locations (optional)
- `outdir`: Output directory for results (default: "outdir")

**Likelihood Types** (defined in `config/schemas/likelihoods.py`, re-exported from `config/schema.py`):
1. `GWLikelihoodConfig` - Gravitational wave events (pre-sampled)
   - `events`: list of `GWEventConfig` objects — two modes per event:
     - **Pre-trained flow** (default): set `nf_model_dir` to a trained flow directory, or omit to use a built-in preset
     - **From bilby result**: set `from_bilby_result` to a bilby HDF5 path; jester extracts posterior samples and trains a flow automatically via `prepare_gw_flows()` in `run_inference.py`
   - **Conditional flow**: set `posterior_file` (raw posterior NPZ) together with `nf_model_dir` (a flow trained with `condition_names`, p(lambda|m1,m2)); the factory then builds `StackedConditionalGWLikelihood` (masses bootstrap-resampled from `posterior_file`). All events in one `gw` block must be of the same kind (`GWLikelihoodConfig.is_conditional`). Works with smc-pp (`ibis.py` accepts both stacked classes).
   - `GWEventConfig` fields: `name` (required), `nf_model_dir`, `posterior_file`, `from_bilby_result`, `from_npz_file`, `flow_config`, `retrain_flow`
   - `from_bilby_result` and `nf_model_dir` are mutually exclusive; `flow_config`/`retrain_flow` only valid with `from_bilby_result`
   - `use_float32`: evaluate the flows in float32 (MAF + rational quadratic spline only); `event_batch_size`: see "GW likelihood batching" above
2. `NICERLikelihoodConfig` - X-ray timing
   - per pulsar: `amsterdam_model_dir` and/or `maryland_model_dir`, e.g.
     `jesterTOV/inference/flows/models/nicer/j0437/stammler`; relative paths fall back to the
     repo root (`resolve_nicer_model_dir` in `likelihoods/nicer.py`)
   - registry of analyses (Zenodo file, headline M/R, links): `data/nicer_analyses.py`;
     regenerate samples with `data/NICER/download_nicer.py`; docs tables are generated
     from the registry by `docs/overview/likelihoods/generate_nicer_tables.py`
3. `RadioLikelihoodConfig` - Radio pulsar timing
   - database: "FIDUCEO" or "FIDUCEO2"
4. `ChiEFTLikelihoodConfig` - Chiral EFT constraints
   - nb_n: number of density points
5. `REXLikelihoodConfig` - PREX/CREX neutron skin
6. `EOSConstraintsLikelihoodConfig` - EOS physical validity (causality, stability)
7. `TOVConstraintsLikelihoodConfig` - TOV solver success
8. `GammaConstraintsLikelihoodConfig` - Spectral gamma bounds
9. `ZeroLikelihoodConfig` - Prior-only sampling (no data)
10. `MockMassRadiusLikelihoodConfig` - Mock M-R observations from a JSON file
   - The factory builds ONE `StackedMockMassRadiusLikelihood` for all observations (closed-form bivariate
     normal, same mass draws as the per-observation `MockMassRadiusLikelihood`; vmapped over events). It is an
     smc-pp event source. There is no `N_masses_batch_size` any more.

**IMPORTANT**: When modifying any file under `config/schemas/`, update `docs/inference/yaml_reference.md` by hand to keep the user documentation in sync.

### Prior Specification

Priors are specified in `.prior` files using bilby-style Python syntax: (note: the following example is specific for `metamodel` or `metamodel_cse`)

```python
# Nuclear Empirical Parameters (required for MetaModel/MetaModelCSE)
E_sat = UniformPrior(-16.1, -15.9, parameter_names=["E_sat"])
K_sat = UniformPrior(150.0, 300.0, parameter_names=["K_sat"])
Q_sat = UniformPrior(-500.0, 1100.0, parameter_names=["Q_sat"])
Z_sat = UniformPrior(-2500.0, 1500.0, parameter_names=["Z_sat"])
E_sym = UniformPrior(28.0, 45.0, parameter_names=["E_sym"])
L_sym = UniformPrior(10.0, 200.0, parameter_names=["L_sym"])
K_sym = UniformPrior(-400.0, 200.0, parameter_names=["K_sym"])
Q_sym = UniformPrior(-1000.0, 1500.0, parameter_names=["Q_sym"])
Z_sym = UniformPrior(-2000.0, 1500.0, parameter_names=["Z_sym"])

# CSE breaking density (for metamodel_cse transform only)
nbreak = UniformPrior(0.16, 0.32, parameter_names=["nbreak"])
```

**Important notes**:
- All 9 NEP parameters must be present for MetaModel/MetaModelCSE EOS types
- E_sat is now a free parameter (no longer fixed to -16.0 by default)
- CSE grid parameters (p_0, ..., p_N) are added programmatically if `nb_CSE > 0`
- Parameter validation will raise an error if any required parameter is missing from prior

## Key Design Principles

### Transform System

Transforms convert between parameter spaces. Two types:

1. **Sample Transforms** (BijectiveTransform):
   - Applied during sampling with Jacobian corrections
   - Must be invertible (1-to-1 mapping)
   - Examples: LogitTransform for bounded parameters

2. **Likelihood Transforms** (NtoMTransform):
   - Applied before likelihood evaluation
   - Can be N-to-M mapping (e.g., NEP → M-R-Λ curves)
   - No Jacobian corrections
   - **JesterTransform is the single unified likelihood transform**:
     - Handles all EOS types (metamodel, metamodel_cse, spectral)
     - Handles all TOV solver types (gr, anisotropy, scalar_tensor)
     - Use `JesterTransform.from_config(config)` to instantiate

### Sampler Architecture

`JesterSampler` is a base class, with subclasses for different sampler algorithms implemented as subclasses of `JesterSampler`.

## Common Development Tasks

### Adding a New Likelihood

1. **Create likelihood class** in `likelihoods/` inheriting from `LikelihoodBase`
   ```python
   from jesterTOV.inference.base.likelihood import LikelihoodBase

   class MyNewLikelihood(LikelihoodBase):
       def evaluate(self, params: dict, data: Any) -> float:
           """Compute log probability for parameters."""
           # Your implementation here
           return log_prob
   ```

2. **Add Pydantic config model** to `config/schema.py`:
   ```python
   class MyNewLikelihoodConfig(BaseModel):
       type: Literal["my_new_likelihood"]
       enabled: bool = True
       # Add your likelihood-specific parameters here
       param1: float
       param2: int
   ```

3. **Update LikelihoodConfig discriminated union** in `config/schema.py`:
   ```python
   LikelihoodConfig = Annotated[
       Union[
           # ... existing configs ...
           MyNewLikelihoodConfig,
       ],
       Field(discriminator="type"),
   ]
   ```

4. **Add to factory** in `likelihoods/factory.py`:
   ```python
   elif config.type == "my_new_likelihood":
       from .my_new import MyNewLikelihood
       data = load_my_data()  # If needed
       likelihood = MyNewLikelihood(data)
   ```

5. **Update YAML docs**: Open `docs/inference/yaml_reference.md` and add an entry for your new likelihood type under the appropriate category.

6. **Add tests** in `tests/test_inference/test_likelihoods.py`

### Adding a New EOS Model

**Steps**:
1. **Create EOS class** in `jesterTOV/eos/` inheriting from `Interpolate_EOS_model`
   ```python
   from jesterTOV.eos.base import Interpolate_EOS_model
   from jesterTOV.tov.data_classes import EOSData

   class MyNewEOS(Interpolate_EOS_model):
       def construct_eos(self, params: dict[str, float]) -> EOSData:
           """Build EOS from parameters."""
           # Your implementation here
           return EOSData(ns=..., ps=..., hs=..., es=..., ...)

       def get_required_parameters(self) -> list[str]:
           """Return list of required parameter names."""
           return ["param1", "param2", ...]
   ```

2. **Add to JesterTransform factory** in `transforms/transform.py` with an `isinstance` check:
   ```python
   from jesterTOV.inference.config.schema import ..., MyNewEOSConfig

   def _create_eos(config: BaseEOSConfig, ...) -> Interpolate_EOS_model:
       ...
       elif isinstance(config, MyNewEOSConfig):
           from jesterTOV.eos.my_new import MyNewEOS
           return MyNewEOS(...)
       else:
           raise ValueError(f"Unknown EOS config type: {type(config).__name__}")
   ```

3. **Add config class** to `config/schemas/eos.py` and extend the `EOSConfig` union.
   Inherit from `BaseEOSConfig` (any EOS, has `crust_name`) or `BaseMetamodelEOSConfig`
   (metamodel-based, also has `ndat_metamodel`, `nmax_nsat`, `nmin_MM_nsat`):
   ```python
   class MyNewEOSConfig(BaseEOSConfig):
       type: Literal["my_new_eos"] = "my_new_eos"
       # EOS-specific fields

   EOSConfig = Annotated[
       Union[MetamodelEOSConfig, MetamodelCSEEOSConfig, SpectralEOSConfig, MyNewEOSConfig],
       Discriminator("type"),
   ]
   ```

4. **Update YAML docs** (`docs/inference/yaml_reference.md`) and **add tests**

**No need to create new transform classes** - `JesterTransform` handles all EOS × TOV combinations automatically!

### Adding a New TOV Solver

**Steps**:
1. **Create solver class** in `jesterTOV/tov/` inheriting from `TOVSolverBase`
   ```python
   from jesterTOV.tov.base import TOVSolverBase
   from jesterTOV.tov.data_classes import EOSData, TOVSolution, FamilyData

   class MyNewTOVSolver(TOVSolverBase):
       def solve(self, eos_data: EOSData, pc: float,
                 tov_params: dict[str, float]) -> TOVSolution:
           """Solve TOV for single central pressure."""
           # Your implementation here
           return TOVSolution(M=..., R=..., k2=...)

       def construct_family(self, eos_data: EOSData, ndat: int,
                           min_nsat: float,
                           tov_params: dict[str, float]) -> FamilyData:
           """Build M-R-Λ family curves."""
           # Usually uses jax.vmap over self.solve
           return FamilyData(log10pcs=..., masses=..., radii=..., lambdas=...)

       def get_required_parameters(self) -> list[str]:
           """Return list of additional parameters (e.g., coupling constants)."""
           return ["coupling1", "coupling2", ...]
   ```

2. **Add to JesterTransform factory** in `transforms/transform.py` with an `isinstance` check:
   ```python
   from jesterTOV.inference.config.schema import BaseTOVConfig, GRTOVConfig, MyNewTOVConfig

   def _create_tov_solver(config: BaseTOVConfig) -> TOVSolverBase:
       if isinstance(config, GRTOVConfig):
           return GRTOVSolver()
       elif isinstance(config, MyNewTOVConfig):
           from jesterTOV.tov.my_new import MyNewTOVSolver
           return MyNewTOVSolver(...)
       else:
           raise ValueError(f"Unknown TOV config type: {type(config).__name__}")
   ```

3. **Add config class** to `config/schemas/tov.py`, re-export it from `config/schema.py` and `config/__init__.py`, and extend the `TOVConfig` union:
   ```python
   class MyNewTOVConfig(BaseTOVConfig):
       type: Literal["my_new_solver"] = "my_new_solver"  # type: ignore[override]
       # Solver-specific fields

   TOVConfig = Annotated[
       Union[GRTOVConfig, MyNewTOVConfig],
       Discriminator("type"),
   ]
   ```

4. **Update YAML docs** (`docs/inference/yaml_reference.md`) and **add tests**

### Adding a New Sampler

1. **Create sampler class** in `samplers/` inheriting from `JesterSampler`
2. Implement `sample(prng_key, n_samples, ...) -> SamplerOutput`
3. Add to `SAMPLER_REGISTRY` in `samplers/__init__.py`
4. Add Pydantic config to `config/schema.py`
5. Update `SamplerConfig` discriminated union
6. Update `docs/inference/yaml_reference.md` and add tests

### Testing Configuration Changes

```bash
# Validate configuration
uv run run_jester_inference config.yaml --validate-only

# Dry run (setup without sampling)
uv run run_jester_inference config.yaml --dry-run
```

## Important Notes

### JAX Configuration

The inference system enables 64-bit precision by default:
```python
jax.config.update("jax_enable_x64", True)
```

For debugging NaN issues, uncomment:
```python
jax.config.update("jax_debug_nans", True)
```

Top-level `compilation_cache_dir: <dir>` (resolved relative to the config file in `config/parser.py`)
calls `enable_compilation_cache` in `run_inference.py` right after the config is loaded. It sets
`jax_compilation_cache_dir`, calls `compilation_cache.reset_cache()` (so it also works after earlier
compiles), and sets equinox's `EQX_ON_ERROR` to `nan` by patching `equinox._errors.EQX_ON_ERROR`
(read at trace time; the env var alone is only read at import). Without the equinox change, every program
with diffrax/flowjax `eqx.error_if` contains a host callback and is never cached. The TOV kernel's FFI
call uses a registered target name, so kernel programs are cacheable. Tests:
`tests/test_inference/test_compilation_cache.py` (the slow one checks a cache hit in a second process).

### Type Safety with JAX

**Common type ignore patterns** (required due to JAX tracing limitations):

```python
# vmap batches scalar NamedTuple fields → arrays
masses: Float[Array, "n"] = solutions.M  # type: ignore[assignment]

# Diffrax with throw=False guarantees ys populated
R = sol.ys[0][-1]  # type: ignore[index]

# MetaModel guarantees mu populated (but type system sees Optional)
mu: Float[Array, "n"] = eos_data.mu  # type: ignore[assignment]
# TODO: Consider restructuring Interpolate_EOS_model to make mu non-optional
```

**Anti-pattern:** NEVER use runtime assertions in JAX-traced code (fails during tracing). Use type ignore with explanatory comments instead.

## Result Storage System

**InferenceResult Class** (`result.py`):
- HDF5-based storage format for inference results
- Standardized interface for all sampler types
- Includes posterior samples, metadata, and diagnostics

**Storage Structure:**
```
outdir/{result_id}.h5
├─ posterior/               # Parameter samples + derived quantities
│  ├─ <param_name>         # Each parameter as separate dataset
│  └─ log_prob             # Log probability values
├─ metadata/               # Run configuration and statistics
│  ├─ config               # Original YAML config (string)
│  ├─ sampler_type         # Sampler used
│  ├─ n_samples            # Number of samples
│  └─ run_statistics       # ESS, acceptance rates, etc.
└─ histories/              # Diagnostics (optional)
   ├─ log_prob_history     # Evolution during sampling
   └─ ess_history          # ESS over iterations (for SMC)
```

**Key Methods:**
```python
# Create from sampler output
result = InferenceResult.from_sampler(
    sampler_output=output,
    config=config,
    prior=prior,
)

# Save to HDF5
result.save(outdir / "result.h5")

# Load from HDF5
result = InferenceResult.load(outdir / "result.h5")

# Access data
samples = result.posterior["K_sat"]
log_prob = result.posterior["log_prob"]
metadata = result.metadata
```

**Benefits:**
- Portable: HDF5 is language-agnostic, readable by Python, Julia, R, etc.
- Efficient: Compressed storage, fast I/O for large arrays
- Standardized: Consistent format across all sampler types
- Self-documenting: Includes full config and metadata

## File Naming Conventions

- Configuration: `config.yaml`
- Prior specification: `prior.prior` (Python syntax)
- Example configs: `examples/inference/<sampler_type>/<use_case>/config.yaml`
- Output results: `outdir/{result_id}.h5` (HDF5 format)
  - Legacy: `outdir/results_production.npz`, `outdir/eos_samples.npz` (deprecated)

## Parent Project Context

This module is part of jesterTOV (JESTER). See `../../CLAUDE.md` for:
- Development commands (`uv run pytest`, `uv run pre-commit`)
- Code quality standards (black, ruff, pyright)
- Testing philosophy
- Documentation generation
