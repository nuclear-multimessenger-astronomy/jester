# SMC with Random Walk Kernel - Example Configurations

This directory contains example configurations for Sequential Monte Carlo (SMC) sampling with
the Gaussian random-walk Metropolis-Hastings kernel from BlackJAX (`type: "smc-rw"`).

## Directory Structure

Each subdirectory contains a complete configuration for one constraint:

- **`prior/`** - Prior-only sampling (no observational constraints, for testing)
- **`GW170817/`** - Gravitational wave event GW170817
- **`NICER_J0030/`, `NICER_J0437/`, `NICER_J0614/`, `NICER_J0740/`** - NICER X-ray timing of the respective pulsars
- **`chiEFT/`, `chiEFT_peakCSE/`** - Chiral effective field theory constraints (low-density EOS)
- **`radio/`** - Radio pulsar mass measurements (J1614-2230, J0740+6620)
- **`mock_mr/`** - Mock mass-radius measurements

## Running Examples

```bash
cd GW170817
uv run run_jester_inference config.yaml
```

Runs with GW or NICER likelihoods are best run on a GPU.

## Sampler Settings

- **`n_particles`** - 2000-5000 in these examples
- **`n_mcmc_steps: 10`** - Random-walk steps per tempering level
- **`random_walk_sigma`** - Scale of the Gaussian proposal, relative to the covariance of the current particles (0.05-0.1 here)
- **`target_ess: 0.9`** - Effective sample size targeted when choosing the next tempering level

The proposal covariance is re-estimated from the particles at every tempering level. Optionally,
`adaptive_step_size: true` additionally tunes a per-particle step size towards
`target_acceptance_rate` (default 0.234). This helps for narrow, high-SNR posteriors where the
acceptance rate of a fixed `random_walk_sigma` collapses during tempering; for the examples here
it gives the same posterior as the fixed sigma.

## Tuning Recommendations

If the acceptance rate (stored in the result metadata and shown in `smc_diagnostics.png`) is very
low or very high:
1. Adjust `random_walk_sigma`, or set `adaptive_step_size: true`
2. Increase `n_mcmc_steps` (20-50 for difficult posteriors)
3. Increase `n_particles` if the effective sample size stays low

See the YAML reference documentation for all parameters.
