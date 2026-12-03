r"""Registry of the NICER headline analyses shipped with JESTER.

Each published NICER pulse-profile analysis that JESTER supports is described by
one :class:`NICERAnalysis` entry. The entry records where the headline
mass-radius posterior samples live on Zenodo, how to read them, which model and
data set produced them, and the headline mass and radius that the paper quotes.

The training data and the trained normalizing flow of an analysis live together
in one directory, named after the pulsar and the first author of the paper:

.. code-block:: text

    jesterTOV/inference/flows/models/nicer/<pulsar>/<first author>/
        samples.npz        # headline M-R posterior samples (training data)
        config.yaml        # flow training configuration
        flow_weights.eqx   # trained flow
        flow_kwargs.json
        metadata.json
        figures/

Only the headline result of each paper is used. The script
``jesterTOV/inference/data/download_nicer.py`` downloads the Zenodo files,
extracts the headline samples and writes the training configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SampleFormat = Literal[
    "mass_radius",
    "radius_mass",
    "radius_mass_weight",
    "weight_loglike_mass_radius",
]
"""Column layout of a source file.

- ``mass_radius``: equal-weight samples, column 0 is mass, column 1 is radius.
- ``radius_mass``: equal-weight samples, column 0 is radius, column 1 is mass.
- ``radius_mass_weight``: weighted samples (radius, mass, weight).
- ``weight_loglike_mass_radius``: a raw MultiNest chain
  (weight, -2 log L, mass, radius).
"""

#: Repository root (the directory that contains the ``jesterTOV`` package).
REPO_ROOT: Path = Path(__file__).resolve().parents[3]

#: Directory that holds one sub-directory per pulsar and analysis.
NICER_FLOWS_DIR: Path = (
    REPO_ROOT / "jesterTOV" / "inference" / "flows" / "models" / "nicer"
)

#: Cache for the raw Zenodo downloads (gitignored, can be tens of GB).
ZENODO_CACHE_DIR: Path = (
    REPO_ROOT / "jesterTOV" / "inference" / "data" / "NICER" / "zenodo_data"
)


@dataclass(frozen=True)
class HeadlineValue:
    """A headline value quoted by a paper as median with asymmetric errors."""

    median: float
    plus: float
    minus: float

    @property
    def lower(self) -> float:
        return self.median - self.minus

    @property
    def upper(self) -> float:
        return self.median + self.plus


@dataclass(frozen=True)
class NICERAnalysis:
    """One published NICER analysis and its headline M-R posterior.

    Attributes
    ----------
    pulsar : str
        Short pulsar name used in directory names, e.g. ``"j0437"``.
    author : str
        Last name of the first author in lower case, e.g. ``"stammler"``.
    psr_name : str
        Full pulsar name, e.g. ``"J0437-4715"``.
    label : str
        Human-readable citation, e.g. ``"Stammler et al. 2026"``.
    group : str
        ``"amsterdam"`` or ``"maryland"``.
    inspire_id : int
        INSPIRE-HEP literature record number.
    inspire_texkey : str
        INSPIRE-HEP BibTeX key.
    arxiv_id : str
        arXiv identifier.
    reference : str
        Journal reference, or the arXiv identifier if not yet published.
    zenodo_record : int
        Zenodo record number of the data release.
    zenodo_file : str
        Name of the file to download from the Zenodo record.
    archive_member : str | None
        Path of the samples file inside ``zenodo_file`` if that is a tarball.
        The member is matched by suffix, so the archive's top-level directory
        can be left out.
    sample_format : SampleFormat
        Column layout of the samples file.
    model : str
        Hot-spot model of the headline run.
    data : str
        Data sets used in the headline run.
    notes : str
        Short description of the headline run (atmosphere, priors, caveats).
    mass : HeadlineValue
        Headline mass in solar masses (68% credible interval).
    radius : HeadlineValue
        Headline equatorial radius in km (68% credible interval).
    release_note : str | None
        Set when the public samples do not reproduce the quoted headline
        values, explaining the difference.
    """

    pulsar: str
    author: str
    psr_name: str
    label: str
    group: Literal["amsterdam", "maryland"]
    inspire_id: int
    inspire_texkey: str
    arxiv_id: str
    reference: str
    zenodo_record: int
    zenodo_file: str
    archive_member: str | None
    sample_format: SampleFormat
    model: str
    data: str
    notes: str
    mass: HeadlineValue
    radius: HeadlineValue
    release_note: str | None = None

    @property
    def key(self) -> str:
        """Identifier of the analysis, e.g. ``"j0437/stammler"``."""
        return f"{self.pulsar}/{self.author}"

    @property
    def year(self) -> int:
        """Publication year, taken from :attr:`label`."""
        return int(self.label.split()[-1])

    @property
    def model_dir(self) -> Path:
        """Absolute path of the directory with samples and trained flow."""
        return NICER_FLOWS_DIR / self.pulsar / self.author

    @property
    def relative_model_dir(self) -> str:
        """Path of :attr:`model_dir` relative to the repository root."""
        return self.model_dir.relative_to(REPO_ROOT).as_posix()

    @property
    def samples_file(self) -> Path:
        """Absolute path of the extracted headline samples."""
        return self.model_dir / "samples.npz"

    @property
    def inspire_url(self) -> str:
        return f"https://inspirehep.net/literature/{self.inspire_id}"

    @property
    def zenodo_url(self) -> str:
        return f"https://zenodo.org/records/{self.zenodo_record}"

    @property
    def zenodo_file_url(self) -> str:
        return f"{self.zenodo_url}/files/{self.zenodo_file}"

    @property
    def cache_path(self) -> Path:
        """Where the downloaded Zenodo file is cached."""
        return ZENODO_CACHE_DIR / str(self.zenodo_record) / self.zenodo_file


NICER_ANALYSES: tuple[NICERAnalysis, ...] = (
    # ------------------------------------------------------------------
    # PSR J0030+0451
    # ------------------------------------------------------------------
    NICERAnalysis(
        pulsar="j0030",
        author="riley",
        psr_name="J0030+0451",
        label="Riley et al. 2019",
        group="amsterdam",
        inspire_id=1770425,
        inspire_texkey="Riley:2019yda",
        arxiv_id="1912.05702",
        reference="ApJL 887, L21",
        zenodo_record=7096789,
        zenodo_file="A_NICER_VIEW_OF_PSR_J0030p0451.tar.gz",
        archive_member="A_NICER_VIEW_OF_PSR_J0030p0451/ST_PST/ST_PST__M_R.txt",
        sample_format="weight_loglike_mass_radius",
        model="ST+PST",
        data="NICER",
        notes="Headline model chosen as the one with the largest likelihood.",
        mass=HeadlineValue(1.34, 0.15, 0.16),
        radius=HeadlineValue(12.71, 1.14, 1.19),
    ),
    NICERAnalysis(
        pulsar="j0030",
        author="miller",
        psr_name="J0030+0451",
        label="Miller et al. 2019",
        group="maryland",
        inspire_id=1770430,
        inspire_texkey="Miller:2019cac",
        arxiv_id="1912.05705",
        reference="ApJL 887, L24",
        zenodo_record=3473466,
        zenodo_file="J0030_3spot_RM.txt",
        archive_member=None,
        sample_format="radius_mass",
        model="three oval spots",
        data="NICER",
        notes="Three-oval model, slightly preferred over two ovals by the evidence.",
        mass=HeadlineValue(1.44, 0.15, 0.14),
        radius=HeadlineValue(13.02, 1.24, 1.06),
    ),
    NICERAnalysis(
        pulsar="j0030",
        author="vinciguerra",
        psr_name="J0030+0451",
        label="Vinciguerra et al. 2024",
        group="amsterdam",
        inspire_id=2689277,
        inspire_texkey="Vinciguerra:2023qxq",
        arxiv_id="2308.09469",
        reference="ApJ 961, 62",
        zenodo_record=8239000,
        zenodo_file="updated_analyses_PSRJ0030_up_to_2018_NICER_data.tar.gz",
        archive_member=(
            "updated_analyses_PSRJ0030_up_to_2018_NICER_data/PDT_U/NICERxXMM/"
            "PDTU_LR_1klp_et0p1_se0p8/PDTU_outputs/run1/"
            "pdtu_NICERxXMM_preliminary_run1_nlive1k_eff0p8_et0p1_MMoff_noIS_tol-1"
            "post_equal_weights.dat"
        ),
        sample_format="mass_radius",
        model="PDT-U",
        data="NICER + XMM-Newton",
        notes=(
            "The paper names no single headline result; PDT-U with NICER and "
            "XMM-Newton is the model preferred by the evidence."
        ),
        mass=HeadlineValue(1.70, 0.18, 0.19),
        radius=HeadlineValue(14.44, 0.88, 1.05),
    ),
    NICERAnalysis(
        pulsar="j0030",
        author="kini",
        psr_name="J0030+0451",
        label="Kini et al. 2026",
        group="amsterdam",
        inspire_id=3124385,
        inspire_texkey="Kini:2026rjx",
        arxiv_id="2602.23743",
        reference="ApJ 1005, 201",
        zenodo_record=18741942,
        zenodo_file="equal_weight_samples_PDTU.txt",
        archive_member=None,
        sample_format="mass_radius",
        model="PDT-U",
        data="NICER (2017-2023) + XMM-Newton",
        notes="Six years of NICER data; PDT-U is preferred over ST+PDT by the evidence.",
        mass=HeadlineValue(1.43, 0.20, 0.17),
        radius=HeadlineValue(12.68, 1.31, 1.04),
    ),
    # ------------------------------------------------------------------
    # PSR J0437-4715
    # ------------------------------------------------------------------
    NICERAnalysis(
        pulsar="j0437",
        author="choudhury",
        psr_name="J0437-4715",
        label="Choudhury et al. 2024",
        group="amsterdam",
        inspire_id=2806113,
        inspire_texkey="Choudhury:2024xbk",
        arxiv_id="2407.06789",
        reference="ApJL 971, L20",
        zenodo_record=13766753,
        zenodo_file="headline_result_samples_and_contours.tar.gz",
        archive_member=(
            "headline_result_samples_and_contours/samples/"
            "J0437_3C50_BKG_AGN_hiMN_lowXPSI_mrsamples_post_equal_weights.dat"
        ),
        sample_format="mass_radius",
        model="CST+PDT",
        data="NICER (3C50 background + AGN constraint)",
        notes="Radio-timing priors on mass, distance and inclination (PPTA-DR3).",
        mass=HeadlineValue(1.418, 0.037, 0.037),
        radius=HeadlineValue(11.36, 0.95, 0.63),
    ),
    NICERAnalysis(
        pulsar="j0437",
        author="stammler",
        psr_name="J0437-4715",
        label="Stammler et al. 2026",
        group="amsterdam",
        inspire_id=3221693,
        inspire_texkey="Stammler:2026xaq",
        arxiv_id="2610.41846",
        reference="arXiv:2610.41846",
        zenodo_record=23041300,
        zenodo_file="J0437_MR_headline_samples_and_contours.tar.gz",
        archive_member=(
            "J0437_MR_headline_samples_and_contours/J0437_MR_post_equal_weights.dat"
        ),
        sample_format="mass_radius",
        model="ST+PDT+EL+PL",
        data="NICER + XMM-Newton + NuSTAR + HST (FUV)",
        notes=(
            "Multi-wavelength fit: hot spots plus emission from the rest of the "
            "surface (EL) and a power law (PL); PPTA radio priors."
        ),
        mass=HeadlineValue(1.377, 0.038, 0.034),
        radius=HeadlineValue(11.35, 0.40, 0.39),
    ),
    NICERAnalysis(
        pulsar="j0437",
        author="miller",
        psr_name="J0437-4715",
        label="Miller et al. 2026",
        group="maryland",
        inspire_id=3091115,
        inspire_texkey="Miller:2025qfq",
        arxiv_id="2512.08790",
        reference="ApJL 1000, L48",
        zenodo_record=17833896,
        zenodo_file="J0437_NICER_RM.txt",
        archive_member=None,
        sample_format="radius_mass_weight",
        model="three circular spots + Gaussian power law",
        data="NICER (3C50 + AGN background)",
        notes=(
            "The featured model of the paper (model 5); the three power-law models "
            "have similar evidence."
        ),
        mass=HeadlineValue(1.431, 0.043, 0.043),
        radius=HeadlineValue(13.892, 1.250, 2.069),
        release_note=(
            "The paper quotes its emcee follow-up run (R = 13.89, 68% range "
            "11.82-15.14 km). The Zenodo samples of the same model give a slightly "
            "broader radius posterior, R = 14.12 (11.90-15.48) km."
        ),
    ),
    # ------------------------------------------------------------------
    # PSR J0614-3329
    # ------------------------------------------------------------------
    NICERAnalysis(
        pulsar="j0614",
        author="mauviard",
        psr_name="J0614-3329",
        label="Mauviard et al. 2025",
        group="amsterdam",
        inspire_id=2936527,
        inspire_texkey="Mauviard:2025dmd",
        arxiv_id="2506.14883",
        reference="ApJ 995, 60",
        zenodo_record=17380576,
        zenodo_file="Headline_Contours_and_Samples.tar.gz",
        archive_member=(
            "Headline_Contours_and_Samples/samples/"
            "J0614_ST+PDT_Headline_MR_samples_post_equal_weights.dat"
        ),
        sample_format="mass_radius",
        model="ST+PDT",
        data="NICER + XMM-Newton",
        notes="MeerKAT radio-timing priors on mass and inclination.",
        mass=HeadlineValue(1.44, 0.06, 0.07),
        radius=HeadlineValue(10.29, 1.01, 0.86),
    ),
    NICERAnalysis(
        pulsar="j0614",
        author="miller",
        psr_name="J0614-3329",
        label="Miller et al. 2026",
        group="maryland",
        inspire_id=3198468,
        inspire_texkey="Miller:2026vpr",
        arxiv_id="2609.00965",
        reference="arXiv:2609.00965",
        zenodo_record=22131748,
        zenodo_file="J0614_NICER_rm.txt",
        archive_member=None,
        sample_format="radius_mass_weight",
        model="three circular spots",
        data="NICER",
        notes="Joint fits with XMM-Newton are not used: they underpredict the XMM counts.",
        mass=HeadlineValue(1.436, 0.072, 0.070),
        radius=HeadlineValue(11.16, 1.61, 1.28),
    ),
    # ------------------------------------------------------------------
    # PSR J0740+6620
    # ------------------------------------------------------------------
    NICERAnalysis(
        pulsar="j0740",
        author="riley",
        psr_name="J0740+6620",
        label="Riley et al. 2021",
        group="amsterdam",
        inspire_id=1863307,
        inspire_texkey="Riley:2021pdl",
        arxiv_id="2105.06980",
        reference="ApJL 918, L27",
        zenodo_record=7096886,
        zenodo_file="A_NICER_VIEW_OF_PSR_J0740+6620.tar.gz",
        archive_member=(
            "STU/NICERxXMM/FI_H/run10/"
            "NICER_x_XMM_J0740__XPSI_STU_NSX_FIH__mass_radius.txt"
        ),
        sample_format="mass_radius",
        model="ST-U",
        data="NICER + XMM-Newton",
        notes=(
            "Headline run10 (40k live points); radio-timing priors (NANOGrav + "
            "CHIME); radius prior capped at 16 km. The separately uploaded run11 "
            "(4k live points, corrected XMM background) gives R = 12.22 km."
        ),
        mass=HeadlineValue(2.072, 0.067, 0.066),
        radius=HeadlineValue(12.39, 1.30, 0.98),
    ),
    NICERAnalysis(
        pulsar="j0740",
        author="miller",
        psr_name="J0740+6620",
        label="Miller et al. 2021",
        group="maryland",
        inspire_id=1863305,
        inspire_texkey="Miller:2021qha",
        arxiv_id="2105.06979",
        reference="ApJL 918, L28",
        zenodo_record=4670689,
        zenodo_file="NICER+XMM_J0740_RM.txt",
        archive_member=None,
        sample_format="radius_mass_weight",
        model="two circular spots",
        data="NICER + XMM-Newton (nominal relative calibration)",
        notes="No upper limit on the radius prior.",
        mass=HeadlineValue(2.062, 0.090, 0.091),
        radius=HeadlineValue(13.713, 2.613, 1.504),
    ),
    NICERAnalysis(
        pulsar="j0740",
        author="salmi",
        psr_name="J0740+6620",
        label="Salmi et al. 2024",
        group="amsterdam",
        inspire_id=2800506,
        inspire_texkey="Salmi:2024aum",
        arxiv_id="2406.14466",
        reference="ApJ 974, 294",
        zenodo_record=10519473,
        zenodo_file="mr_samples_and_contours.tar.gz",
        archive_member=(
            "mr_samples_and_contours/"
            "J0740_gamma_NxX_lp40k_se001_mrsamples_post_equal_weights.dat"
        ),
        sample_format="mass_radius",
        model="ST-U",
        data="NICER (3.6 yr) + XMM-Newton",
        notes="High-resolution headline run; radius prior capped at 16 km.",
        mass=HeadlineValue(2.073, 0.069, 0.069),
        radius=HeadlineValue(12.49, 1.28, 0.88),
    ),
    NICERAnalysis(
        pulsar="j0740",
        author="dittmann",
        psr_name="J0740+6620",
        label="Dittmann et al. 2024",
        group="maryland",
        inspire_id=2800538,
        inspire_texkey="Dittmann:2024mbo",
        arxiv_id="2406.14467",
        reference="ApJ 974, 295",
        zenodo_record=10215109,
        zenodo_file="J0740_NICERXMM_full_mr.txt",
        archive_member=None,
        sample_format="radius_mass_weight",
        model="two circular spots",
        data="NICER (3.6 yr) + XMM-Newton",
        notes="Fully ionized hydrogen atmosphere; no upper limit on the radius prior.",
        mass=HeadlineValue(2.066, 0.089, 0.090),
        radius=HeadlineValue(12.92, 2.09, 1.13),
    ),
    # ------------------------------------------------------------------
    # PSR J1614-2230
    # ------------------------------------------------------------------
    NICERAnalysis(
        pulsar="j1614",
        author="mauviard",
        psr_name="J1614-2230",
        label="Mauviard et al. 2026",
        group="amsterdam",
        inspire_id=3198396,
        inspire_texkey="Mauviard:2026gzc",
        arxiv_id="2609.00172",
        reference="arXiv:2609.00172",
        zenodo_record=22163155,
        zenodo_file="MR_samples_and_contours_J1614.tar.gz",
        archive_member="J1614_STU_40kLP_0p03SE_0p1ET_mrsamples_post_equal_weights",
        sample_format="mass_radius",
        model="ST-U",
        data="NICER + XMM-Newton + Chandra",
        notes="NANOGrav 15-yr radio-timing priors on mass, inclination and distance.",
        mass=HeadlineValue(1.937, 0.012, 0.013),
        radius=HeadlineValue(10.06, 1.25, 0.87),
    ),
)


def get_nicer_analysis(key: str) -> NICERAnalysis:
    """Return the analysis with the given key, e.g. ``"j0437/stammler"``."""
    for analysis in NICER_ANALYSES:
        if analysis.key == key.lower():
            return analysis
    available = ", ".join(a.key for a in NICER_ANALYSES)
    raise KeyError(f"Unknown NICER analysis '{key}'. Available: {available}")


def latest_nicer_analyses() -> tuple[NICERAnalysis, ...]:
    """The most recent analysis of each group for each pulsar.

    These are the analyses used in the example configurations and in the
    mass-radius figure of the documentation.
    """
    latest: dict[tuple[str, str], NICERAnalysis] = {}
    for analysis in NICER_ANALYSES:
        slot = (analysis.pulsar, analysis.group)
        if slot not in latest or analysis.year > latest[slot].year:
            latest[slot] = analysis
    return tuple(a for a in NICER_ANALYSES if latest[(a.pulsar, a.group)] is a)
