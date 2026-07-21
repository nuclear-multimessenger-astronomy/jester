r"""Factory functions for creating likelihoods from configuration"""

import json
from pathlib import Path

from ..config.schema import (
    LikelihoodConfig,
    GWEventConfig,
    GWLikelihoodConfig,
    GWResampledLikelihoodConfig,
    NICERLikelihoodConfig,
    NICERKDELikelihoodConfig,
    RadioLikelihoodConfig,
    ChiEFTLikelihoodConfig,
    EOSConstraintsLikelihoodConfig,
    TOVConstraintsLikelihoodConfig,
    EsymConstraintsLikelihoodConfig,
    GammaConstraintsLikelihoodConfig,
    DeprecatedConstraintsLikelihoodConfig,
    REXLikelihoodConfig,
    ZeroLikelihoodConfig,
    MockMassRadiusLikelihoodConfig,
)
from .combined import CombinedLikelihood, ZeroLikelihood
from . import gw as gw_module
from .gw import GWLikelihood, GWLikelihoodResampled, StackedGWLikelihood
from jesterTOV.inference.base.likelihood import LikelihoodBase
from jesterTOV.inference.flows.flow import Flow
from .nicer import NICERLikelihood, NICERKDELikelihood
from .radio import RadioTimingLikelihood
from .chieft import ChiEFTLikelihood
from .constraints import (
    ConstraintEOSLikelihood,
    ConstraintTOVLikelihood,
    ConstraintEsymLikelihood,
    ConstraintGammaLikelihood,
)
from jesterTOV.logging_config import get_logger

logger = get_logger("jester")

# Preset flow model directories for GW events with trained flows
# Paths are relative to jesterTOV/inference/ directory
GW_EVENT_PRESETS = {
    "GW170817": "flows/models/gw_maf/gw170817/gw170817_gwtc1_lowspin",
    "GW190425": "flows/models/gw_maf/gw190425/gw190425_phenompnrt_ls",
}


def get_gw_model_dir(event: GWEventConfig) -> str:
    """
    Get model directory for a GW event config, using presets if no path is provided.

    Parameters
    ----------
    event : GWEventConfig
        Typed GW event configuration.

    Returns
    -------
    str
        Absolute path to model directory.

    Raises
    ------
    ValueError
        If ``nf_model_dir`` is not provided and the event is not in presets.
    """
    event_name = event.name
    # Normalize event name to uppercase for preset lookup
    event_name_upper = event_name.upper()

    # If nf_model_dir is provided and not empty, use it directly
    if event.nf_model_dir:
        return str(Path(event.nf_model_dir).resolve())

    # Check if event is in presets
    if event_name_upper not in GW_EVENT_PRESETS:
        raise ValueError(
            f"No nf_model_dir provided for event '{event_name}' and event is not in presets. "
            f"Available presets: {list(GW_EVENT_PRESETS.keys())}. "
            f"Please provide nf_model_dir explicitly in the configuration."
        )

    # Get preset path and convert to absolute
    preset_path = GW_EVENT_PRESETS[event_name_upper]
    # Resolve relative to jesterTOV/inference directory
    inference_dir = Path(__file__).parent.parent
    model_dir_abs = (inference_dir / preset_path).resolve()

    # Log warning that we're using default path
    logger.warning(
        f"No nf_model_dir provided for event '{event_name}'. "
        f"Using default preset path: {model_dir_abs}"
    )

    return str(model_dir_abs)


def create_likelihood(
    config: LikelihoodConfig,
):
    """
    Create likelihood from configuration

    Parameters
    ----------
    config : LikelihoodConfig
        Likelihood configuration (discriminated union)

    Returns
    -------
    LikelihoodBase or None
        Configured likelihood instance, or None if disabled
    """
    if not config.enabled:
        return None

    # Type narrowing with match statement
    match config:
        case GWLikelihoodConfig() | GWResampledLikelihoodConfig():
            # GW likelihoods are handled specially in create_combined_likelihood
            # This function should not be called directly for GW type
            raise RuntimeError(
                "GW likelihoods should be created via create_combined_likelihood, "
                "not create_likelihood directly"
            )

        case NICERLikelihoodConfig() | NICERKDELikelihoodConfig():
            # NICER likelihoods are handled specially in create_combined_likelihood
            # This function should not be called directly for NICER types
            raise RuntimeError(
                "NICER likelihoods should be created via create_combined_likelihood, "
                "not create_likelihood directly"
            )

        case RadioLikelihoodConfig():
            # Radio timing likelihoods are handled specially in create_combined_likelihood
            # This function should not be called directly for radio type
            raise RuntimeError(
                "Radio timing likelihoods should be created via create_combined_likelihood, "
                "not create_likelihood directly"
            )

        case MockMassRadiusLikelihoodConfig():
            # Mock M-R likelihoods are handled specially in create_combined_likelihood
            # (one likelihood is created per observation in the JSON file)
            raise RuntimeError(
                "Mock mass-radius likelihoods should be created via create_combined_likelihood, "
                "not create_likelihood directly"
            )

        case ChiEFTLikelihoodConfig():
            return ChiEFTLikelihood(
                low_filename=config.low_filename,
                high_filename=config.high_filename,
                nb_n=config.nb_n,
            )

        case REXLikelihoodConfig():
            # FIXME: Implement load_rex_posterior(experiment_name) -> gaussian_kde
            # This should load PREX/CREX posterior KDE from data files
            # For now, raise NotImplementedError
            raise NotImplementedError(
                f"REX likelihood data loading not implemented. "
                f"Need to implement load_rex_posterior('{config.experiment_name}') -> gaussian_kde"
            )

        case EOSConstraintsLikelihoodConfig():
            return ConstraintEOSLikelihood(
                penalty_causality=config.penalty_causality,
                penalty_stability=config.penalty_stability,
                penalty_pressure=config.penalty_pressure,
            )

        case TOVConstraintsLikelihoodConfig():
            return ConstraintTOVLikelihood(
                penalty_tov=config.penalty_tov,
            )

        case EsymConstraintsLikelihoodConfig():
            return ConstraintEsymLikelihood(
                penalty_esym=config.penalty_esym,
            )

        case GammaConstraintsLikelihoodConfig():
            return ConstraintGammaLikelihood(
                penalty_gamma=config.penalty_gamma,
            )

        case DeprecatedConstraintsLikelihoodConfig():
            # Handle deprecated combined constraints
            logger.warning(
                "Using deprecated 'constraints' likelihood type. "
                "Please use 'constraints_eos' + 'constraints_tov' instead."
            )
            # Create combined likelihood with both EOS and TOV constraints
            eos_constraint = ConstraintEOSLikelihood(
                penalty_causality=config.penalty_causality,
                penalty_stability=config.penalty_stability,
                penalty_pressure=config.penalty_pressure,
            )
            tov_constraint = ConstraintTOVLikelihood(
                penalty_tov=config.penalty_tov,
            )
            return CombinedLikelihood([eos_constraint, tov_constraint])

        case ZeroLikelihoodConfig():
            return ZeroLikelihood()

        case _:
            raise ValueError(f"Unknown likelihood type: {config.type}")


def create_combined_likelihood(
    likelihood_configs: list[LikelihoodConfig],
):
    """
    Create combined likelihood from list of configs

    Parameters
    ----------
    likelihood_configs : list[LikelihoodConfig]
        List of likelihood configurations

    Returns
    -------
    LikelihoodBase
        Combined likelihood or single likelihood

    Raises
    ------
    ValueError
        If no likelihoods are enabled
    """
    likelihoods = []

    for config in likelihood_configs:
        if not config.enabled:
            continue

        # Use match statement for type narrowing
        match config:
            # Special handling for GW likelihoods (presampled). A single event uses
            # GWLikelihood; several events are evaluated together by one
            # StackedGWLikelihood when their flows share an architecture (this
            # avoids the compile-time and memory cost of one likelihood per event),
            # and otherwise fall back to one GWLikelihood per event.
            case GWLikelihoodConfig():
                likelihoods.extend(_create_gw_likelihoods(config))

            # Special handling for GW likelihoods with resampling: create one likelihood per event
            case GWResampledLikelihoodConfig():
                # Create one GWLikelihoodResampled per event
                for event in config.events:
                    # Get model directory (use preset if not provided)
                    # GWResampledLikelihoodConfig still uses dict[str, str] events
                    model_dir = get_gw_model_dir(
                        GWEventConfig(
                            name=event["name"],
                            nf_model_dir=event.get("model_dir"),
                        )
                    )

                    gw_likelihood = GWLikelihoodResampled(
                        event_name=event["name"],
                        model_dir=model_dir,
                        penalty_value=config.penalty_value,
                        N_masses_evaluation=config.N_masses_evaluation,
                        N_masses_batch_size=config.N_masses_batch_size,
                    )
                    likelihoods.append(gw_likelihood)

            # Special handling for NICER likelihoods (flow-based): create one likelihood per pulsar
            case NICERLikelihoodConfig():
                # Create one NICERLikelihood (flow-based) per pulsar
                for pulsar in config.pulsars:
                    nicer_likelihood = NICERLikelihood(
                        psr_name=pulsar["name"],
                        amsterdam_model_dir=pulsar.get("amsterdam_model_dir"),
                        maryland_model_dir=pulsar.get("maryland_model_dir"),
                        N_masses_evaluation=config.N_masses_evaluation,
                        N_masses_batch_size=config.N_masses_batch_size,
                        seed=config.seed,
                    )
                    likelihoods.append(nicer_likelihood)

            # Special handling for NICER KDE likelihoods (legacy): create one likelihood per pulsar
            case NICERKDELikelihoodConfig():
                # Create one NICERKDELikelihood (KDE-based) per pulsar
                for pulsar in config.pulsars:
                    nicer_kde_likelihood = NICERKDELikelihood(
                        psr_name=pulsar["name"],
                        amsterdam_samples_file=pulsar["amsterdam_samples_file"],
                        maryland_samples_file=pulsar["maryland_samples_file"],
                        N_masses_evaluation=config.N_masses_evaluation,
                        N_masses_batch_size=config.N_masses_batch_size,
                    )
                    likelihoods.append(nicer_kde_likelihood)

            # Special handling for radio timing likelihoods: create one likelihood per pulsar
            case RadioLikelihoodConfig():
                # Create one RadioTimingLikelihood per pulsar
                for pulsar in config.pulsars:
                    # Type checker needs help since dict values are str | float
                    psr_name = pulsar["name"]
                    assert isinstance(psr_name, str), "name must be a string"
                    mass_mean = pulsar["mass_mean"]
                    assert isinstance(
                        mass_mean, (int, float)
                    ), "mass_mean must be a number"
                    mass_std = pulsar["mass_std"]
                    assert isinstance(
                        mass_std, (int, float)
                    ), "mass_std must be a number"

                    radio_likelihood = RadioTimingLikelihood(
                        psr_name=psr_name,
                        mean=float(mass_mean),
                        std=float(mass_std),
                        penalty_value=config.penalty_value,
                    )
                    likelihoods.append(radio_likelihood)

            # Special handling for mock M-R likelihoods: create one likelihood per observation
            case MockMassRadiusLikelihoodConfig():
                from .mock_mr import MockMassRadiusLikelihood

                json_path = Path(config.json_file).resolve()
                with open(json_path) as f:
                    observations = json.load(f)

                for obs in observations:
                    mock_likelihood = MockMassRadiusLikelihood(
                        psr_name=obs["name"],
                        mean_mass=float(obs["mean_mass"]),
                        mean_radius=float(obs["mean_radius"]),
                        std_mass=float(obs["std_mass"]),
                        std_radius=float(obs["std_radius"]),
                        correlation=float(obs["correlation"]),
                        penalty_value=config.penalty_value,
                        N_masses_evaluation=config.N_masses_evaluation,
                        N_masses_batch_size=config.N_masses_batch_size,
                        seed=config.seed,
                    )
                    likelihoods.append(mock_likelihood)

            case _:
                # For other likelihoods, use standard creation
                likelihood = create_likelihood(config)
                if likelihood is not None:
                    likelihoods.append(likelihood)

    if len(likelihoods) == 0:
        raise ValueError("No likelihoods enabled in configuration")
    elif len(likelihoods) == 1:
        return likelihoods[0]
    else:
        return CombinedLikelihood(likelihoods)


def _create_gw_likelihoods(config: GWLikelihoodConfig) -> list[LikelihoodBase]:
    """Build the likelihood(s) for a presampled GW config.

    Returns a single ``GWLikelihood`` for one event, a single
    ``StackedGWLikelihood`` for several events whose flows share an architecture,
    and one ``GWLikelihood`` per event otherwise. All three give the same total
    log-likelihood for the same seed.
    """
    event_names = [event.name for event in config.events]
    model_dirs = [get_gw_model_dir(event) for event in config.events]

    def per_event() -> list[LikelihoodBase]:
        return [
            GWLikelihood(
                event_name=name,
                model_dir=model_dir,
                penalty_value=config.penalty_value,
                N_masses_evaluation=config.N_masses_evaluation,
                N_masses_batch_size=config.N_masses_batch_size,
                seed=config.seed,
                use_float32=config.use_float32,
            )
            for name, model_dir in zip(event_names, model_dirs)
        ]

    if len(event_names) == 1:
        return per_event()

    signatures = {
        gw_module._flow_architecture_signature(Flow.from_directory(d))
        for d in model_dirs
    }
    if len(signatures) > 1:
        logger.warning(
            f"GW events {event_names} use flows with different architectures and "
            "cannot be stacked; evaluating one GWLikelihood per event instead."
        )
        return per_event()

    return [
        StackedGWLikelihood(
            event_names=event_names,
            model_dirs=model_dirs,
            penalty_value=config.penalty_value,
            N_masses_evaluation=config.N_masses_evaluation,
            N_masses_batch_size=config.N_masses_batch_size,
            event_batch_size=config.event_batch_size,
            seed=config.seed,
            use_float32=config.use_float32,
        )
    ]
