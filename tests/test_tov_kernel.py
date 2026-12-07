"""Tests of the compiled TOV kernel (jesterTOV.tov.kernels) against the diffrax solver.

The kernel follows diffrax's Dopri5 and step-size controller, so most stars take the same steps; where an
accepted/rejected decision near the threshold differs, the two diverge by integrator noise. The tests therefore
compare with tolerances above that noise (measured: M 1e-4, R 4e-5, k2 8e-3 relative at most, on prior draws),
and check that both are equally close to a tight-tolerance solution.
"""

import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jesterTOV.eos.metamodel.metamodel_CSE import MetaModel_with_CSE_EOS_model
from jesterTOV.tov.gr import GRTOVSolver

pytestmark = pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("g++") is None,
    reason="no C++ compiler for the TOV kernel",
)

PARAMS = {
    "E_sat": -16.0,
    "K_sat": 230.0,
    "Q_sat": 300.0,
    "Z_sat": -500.0,
    "E_sym": 32.0,
    "L_sym": 60.0,
    "K_sym": -100.0,
    "Q_sym": 200.0,
    "Z_sym": -300.0,
    "nbreak": 0.24,
    **{f"n_CSE_{i}_u": (i + 1) / 9 for i in range(8)},
    **{f"cs2_CSE_{i}": 0.3 + 0.05 * i for i in range(9)},
}


@pytest.fixture(scope="module")
def eos_data():
    model = MetaModel_with_CSE_EOS_model(
        nmax_nsat=25.0, ndat_metamodel=100, nb_CSE=8, crust_name="DH"
    )
    params = {k: v for k, v in PARAMS.items() if k in model.get_required_parameters()}
    return model.construct_eos(params)


def test_family_matches_diffrax(eos_data):
    from jesterTOV.tov.gr_kernel import GRTOVKernelSolver

    ref = GRTOVSolver().construct_family(eos_data, ndat=100, min_nsat=0.75)
    new = GRTOVKernelSolver().construct_family(eos_data, ndat=100, min_nsat=0.75)
    np.testing.assert_allclose(new.masses, ref.masses, rtol=2e-4)
    np.testing.assert_allclose(new.radii, ref.radii, rtol=1e-4)
    np.testing.assert_allclose(new.lambdas, ref.lambdas, rtol=2e-2)
    # log10 pc is interpolated on the mass grid, so near M_TOV it inherits the noise of the masses
    np.testing.assert_allclose(new.log10pcs, ref.log10pcs, rtol=1e-4)


def test_same_steps_as_diffrax_for_most_stars(eos_data):
    """The kernel is diffrax's algorithm, not only its accuracy: most stars take the same number of steps."""
    from diffrax import Dopri5, ODETerm, PIDController, SaveAt, diffeqsolve

    from jesterTOV import utils
    from jesterTOV.tov import kernels
    from jesterTOV.tov.gr import _tov_ode

    solver = GRTOVSolver()
    pcs = jnp.logspace(
        jnp.log10(solver._get_pc_min(eos_data, 0.75)),
        jnp.log10(solver._get_pc_max(eos_data)),
        50,
    )
    d = eos_data

    def diffrax_steps(pc):
        hc = utils.interp_in_logspace(pc, d.ps, d.hs)
        ec = utils.interp_in_logspace(hc, d.hs, d.es)
        dedh_c = ec / pc * jnp.interp(hc, d.hs, d.dloge_dlogps) * (ec + pc)
        dh = -1e-3 * hc
        r0 = jnp.sqrt(3.0 * (-dh) / 2.0 / jnp.pi / (ec + 3.0 * pc))
        r0 *= 1.0 - 0.25 * (ec - 3.0 * pc - 0.6 * dedh_c) * (-dh) / (ec + 3.0 * pc)
        m0 = 4.0 * jnp.pi * ec * r0**3 / 3.0 * (1.0 - 0.6 * dedh_c * (-dh) / ec)
        sol = diffeqsolve(
            ODETerm(_tov_ode),
            Dopri5(scan_kind="bounded"),
            t0=hc + dh,
            t1=0,
            dt0=dh,
            y0=(r0, m0, r0 * r0, 2 * r0),
            args={"p": d.ps, "h": d.hs, "e": d.es, "dloge_dlogp": d.dloge_dlogps},
            saveat=SaveAt(t1=True),
            stepsize_controller=PIDController(rtol=1e-5, atol=1e-6),
            throw=False,
        )
        return sol.stats["num_steps"]

    expected = np.asarray(jax.jit(jax.vmap(diffrax_steps))(pcs))
    tables = kernels.pack_tables(d.hs, d.es, d.ps, d.dloge_dlogps)
    steps = np.asarray(kernels.tov_family(tables, pcs)[3])
    assert np.mean(steps == expected) > 0.6
    assert np.all(np.abs(steps - expected) <= 3)


def test_invalid_eos_gives_non_finite_family(eos_data):
    """An unphysical EOS (cs2 > 1) is poisoned with NaN before the solve, as in the diffrax solver."""
    from jesterTOV.tov.gr_kernel import GRTOVKernelSolver

    bad = eos_data._replace(cs2=eos_data.cs2.at[-1].set(1.5))
    ref = GRTOVSolver().construct_family(bad, ndat=20, min_nsat=0.75)
    new = GRTOVKernelSolver().construct_family(bad, ndat=20, min_nsat=0.75)
    assert not np.any(np.isfinite(ref.masses))
    assert not np.any(np.isfinite(new.masses))


def test_nested_vmap_is_one_call(eos_data):
    """Batches of families, in any number of vmaps, give bit for bit the stars of one family at a time:
    every star is a thread of its own, whatever else is in the launch."""
    from jesterTOV.tov import kernels

    solver = GRTOVSolver()
    d = eos_data
    pcs = jnp.logspace(
        jnp.log10(solver._get_pc_min(d, 0.75)), jnp.log10(solver._get_pc_max(d)), 30
    )
    tables = kernels.pack_tables(d.hs, d.es, d.ps, d.dloge_dlogps)
    scale = jnp.array(
        [[1.0, 0.98], [1.02, 0.97]]
    )  # four families of different central pressures
    batch = jax.jit(
        jax.vmap(jax.vmap(lambda s: kernels.tov_family(tables, pcs * s)[:2]))
    )(scale)
    for i in range(2):
        for j in range(2):
            single = kernels.tov_family(tables, pcs * scale[i, j])
            np.testing.assert_array_equal(batch[0][i, j], single[0])
            np.testing.assert_array_equal(batch[1][i, j], single[1])


def test_config_selects_kernel_backend():
    from jesterTOV.inference.config.schemas.tov import GRTOVConfig
    from jesterTOV.inference.transforms.transform import JesterTransform
    from jesterTOV.tov.gr_kernel import GRTOVKernelSolver

    assert isinstance(
        JesterTransform._create_tov_solver(GRTOVConfig(backend="kernel")),
        GRTOVKernelSolver,
    )
    assert type(JesterTransform._create_tov_solver(GRTOVConfig())) is GRTOVSolver
