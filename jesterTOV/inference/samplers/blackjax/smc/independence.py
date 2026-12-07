r"""Independence proposals for the MCMC moves of SMC, fitted to the particles.

Following the independence moves of gw-speed-limit's nested sampler (an ellipsoid fitted to the live
points), a move of SMC-RW can draw its proposal from a distribution fitted to the current particles
rather than step from the particle itself. An accepted independence move replaces a particle by a fresh
draw, whereas a random-walk move only moves it locally; after resampling, where many particles are
copies of a few, this is what makes them distinct again.

The proposal is a multivariate Student-t in the coordinates

.. math::
    z = \operatorname{logit}\left(\frac{x - x_\mathrm{lo}}{x_\mathrm{hi} - x_\mathrm{lo}}\right)

of each bounded (uniform) prior dimension, and :math:`z = x` for unbounded ones, so that every proposal
lies inside the prior box. The posterior has exponential tails in :math:`z` where the prior is uniform,
so the proposal has polynomial (Student-t) tails: a proposal with lighter tails than the target leaves
particles in the tails with large importance weights, and they would rarely move.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln
from jaxtyping import Array, Float


class BoxLogit(NamedTuple):
    """The map between a box (lower, upper; infinite bounds for unbounded dimensions) and logit coordinates."""

    lower: Float[Array, " d"]
    upper: Float[Array, " d"]

    @property
    def bounded(self) -> Array:
        return jnp.isfinite(self.lower) & jnp.isfinite(self.upper)

    def _width(self) -> Array:
        return jnp.where(self.bounded, self.upper - self.lower, 1.0)

    def _lower(self) -> Array:
        return jnp.where(self.bounded, self.lower, 0.0)

    def to_z(self, x: Float[Array, " d"]) -> Float[Array, " d"]:
        u = (x - self._lower()) / self._width()
        u = jnp.clip(u, 1e-15, 1.0 - 1e-15)
        return jnp.where(self.bounded, jnp.log(u) - jnp.log1p(-u), x)

    def to_x(self, z: Float[Array, " d"]) -> Float[Array, " d"]:
        return jnp.where(
            self.bounded, self._lower() + self._width() * jax.nn.sigmoid(z), z
        )

    def log_abs_dz_dx(self, x: Float[Array, " d"]) -> Float[Array, ""]:
        r"""Log of :math:`|dz/dx|`, summed over dimensions: the log density of a point in x is that in z plus this."""
        u = (x - self._lower()) / self._width()
        u = jnp.clip(u, 1e-15, 1.0 - 1e-15)
        per_dim = -(jnp.log(self._width()) + jnp.log(u) + jnp.log1p(-u))
        return jnp.sum(jnp.where(self.bounded, per_dim, 0.0))


def student_t_log_density(
    z: Float[Array, " d"],
    mean: Float[Array, " d"],
    chol: Float[Array, "d d"],
    dof: float,
) -> Float[Array, ""]:
    """Log density of a multivariate Student-t with scale matrix ``chol @ chol.T`` at ``z``."""
    d = z.shape[-1]
    y = jax.scipy.linalg.solve_triangular(chol, z - mean, lower=True)
    maha = jnp.sum(y * y)
    return (
        gammaln(0.5 * (dof + d))
        - gammaln(0.5 * dof)
        - 0.5 * d * jnp.log(dof * jnp.pi)
        - jnp.sum(jnp.log(jnp.abs(jnp.diagonal(chol))))
        - 0.5 * (dof + d) * jnp.log1p(maha / dof)
    )


def sample_student_t(
    key: Array, mean: Float[Array, " d"], chol: Float[Array, "d d"], dof: float
) -> Float[Array, " d"]:
    k_normal, k_chi2 = jax.random.split(key)
    normal = jax.random.normal(k_normal, mean.shape, dtype=mean.dtype)
    chi2 = 2.0 * jax.random.gamma(k_chi2, 0.5 * dof, dtype=mean.dtype)
    return mean + jnp.sqrt(dof / chi2) * (chol @ normal)


def fit_proposal(
    particles: Float[Array, "n d"], box: BoxLogit, scale: float, dof: float
) -> tuple[Float[Array, " d"], Float[Array, "d d"]]:
    """The mean and the Cholesky factor of the scale matrix of the Student-t proposal in z, from the
    particles: the covariance of the particles in z, times ``scale**2``, and divided by dof / (dof - 2)
    so that the proposal's covariance is that of the particles (times ``scale**2``)."""
    z = jax.vmap(box.to_z)(particles)
    mean = jnp.mean(z, axis=0)
    cov = jnp.atleast_2d(jnp.cov(z, rowvar=False))
    d = cov.shape[0]
    cov = cov * scale**2 * (dof - 2.0) / dof
    cov = cov + 1e-12 * jnp.max(jnp.diagonal(cov)) * jnp.eye(d, dtype=cov.dtype)
    return mean, jnp.linalg.cholesky(cov)
