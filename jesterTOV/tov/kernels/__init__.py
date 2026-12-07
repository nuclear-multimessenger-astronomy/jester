r"""Compiled kernels for the TOV equations, called from JAX as XLA custom calls.

The kernel integrates the GR TOV equations with tides for every star of a family, as
:meth:`jesterTOV.tov.gr.GRTOVSolver.solve` does (Dopri5 with diffrax's step-size controller), but as
hand-written C++ (CPU, OpenMP) and CUDA (GPU) rather than a vmapped ``jax.lax.while_loop``. In the JAX
solver, every star of a batch keeps stepping until the slowest has finished, and each step of the loop is
a launch of every kernel of its body; here each star is a thread that stops at its own last step, and a
whole batch of families is one launch.

The libraries are built at first use with the compilers found on the machine (``$CXX`` or ``c++`` for the
CPU, ``$CUDACXX`` or ``nvcc`` for the GPU) into ``$JESTER_KERNEL_DIR`` (default
``~/.cache/jesterTOV/kernels``), in a folder named after a hash of the sources, the JAX version and the
GPU architecture, so that a change of either triggers a new build.

The kernel has no derivatives: it is meant for samplers that only evaluate the likelihood.
"""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int

from jesterTOV.logging_config import get_logger

logger = get_logger("jester")

_SOURCE_DIR = Path(__file__).parent
_SOURCES = ("tov_core.h", "tov_cpu.cc", "tov_gpu.cu")
_TARGET = "jester_tov_family"
_registered: set[str] = set()


def _cache_root() -> Path:
    root = os.environ.get("JESTER_KERNEL_DIR")
    return Path(root) if root else Path.home() / ".cache" / "jesterTOV" / "kernels"


def _source_hash(extra: str) -> str:
    h = hashlib.sha256()
    for name in _SOURCES:
        h.update((_SOURCE_DIR / name).read_bytes())
    h.update(jax.__version__.encode())
    h.update(extra.encode())
    return h.hexdigest()[:16]


def _compile(target: Path, command: list[str]) -> None:
    """Run a compiler into a temporary file and move it into place, under a lock so that concurrent processes
    build a library once."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target.parent / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            out = Path(tmp) / target.name
            cmd = [*command, "-o", str(out)]
            logger.info(f"Building TOV kernel: {' '.join(cmd)}")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(
                    f"Building the TOV kernel failed ({' '.join(cmd)}):\n{result.stderr}"
                )
            os.replace(out, target)


def _cpu_library() -> Path:
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    if cxx is None:
        raise RuntimeError("No C++ compiler found for the TOV kernel (set $CXX).")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-fno-math-errno"]
    if sys.platform != "darwin":
        flags.append("-fopenmp")
    else:
        flags += ["-undefined", "dynamic_lookup"]
    folder = _cache_root() / _source_hash(f"cpu {cxx} {' '.join(flags)}")
    target = folder / "libjester_tov_cpu.so"
    if not target.exists():
        _compile(
            target,
            [
                cxx,
                *flags,
                f"-I{jax.ffi.include_dir()}",
                str(_SOURCE_DIR / "tov_cpu.cc"),
            ],
        )
    return target


def _nvcc() -> str | None:
    for candidate in (
        os.environ.get("CUDACXX"),
        shutil.which("nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _gpu_library() -> Path:
    nvcc = _nvcc()
    if nvcc is None:
        raise RuntimeError(
            "No CUDA compiler found for the TOV kernel on the GPU (set $CUDACXX to nvcc)."
        )
    capability = str(
        getattr(jax.devices("gpu")[0], "compute_capability", "7.0")
    ).replace(".", "")
    flags = [
        "-O3",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        f"-arch=sm_{capability}",
    ]
    folder = _cache_root() / _source_hash(f"gpu {nvcc} {' '.join(flags)}")
    target = folder / "libjester_tov_gpu.so"
    if not target.exists():
        _compile(
            target,
            [
                nvcc,
                *flags,
                f"-I{jax.ffi.include_dir()}",
                str(_SOURCE_DIR / "tov_gpu.cu"),
            ],
        )
    return target


def _register(platform: str) -> None:
    """Build (if needed) and register the kernel of a platform ("cpu" or "gpu") with XLA."""
    if platform in _registered:
        return
    if platform == "cpu":
        lib = ctypes.cdll.LoadLibrary(str(_cpu_library()))
        jax.ffi.register_ffi_target(
            _TARGET, jax.ffi.pycapsule(lib.JesterTovFamilyCpu), platform="cpu"
        )
    else:
        lib = ctypes.cdll.LoadLibrary(str(_gpu_library()))
        jax.ffi.register_ffi_target(
            _TARGET, jax.ffi.pycapsule(lib.JesterTovFamilyGpu), platform="CUDA"
        )
    _registered.add(platform)


def ensure_registered() -> None:
    """Build and register the kernel for the default backend of JAX (and always for the CPU, on which small
    checks run)."""
    _register("cpu")
    if jax.default_backend() == "gpu":
        _register("gpu")


def pack_tables(
    hs: Float[Array, " n"],
    es: Float[Array, " n"],
    ps: Float[Array, " n"],
    dloge_dlogps: Float[Array, " n"],
) -> Float[Array, "5 n"]:
    """The tables of one EOS in the layout of the kernel: log h, log e, log p, h and d log e / d log p."""
    return jnp.stack([jnp.log(hs), jnp.log(es), jnp.log(ps), hs, dloge_dlogps])


def tov_family(
    tables: Float[Array, "... 5 n"],
    pcs: Float[Array, "... ndat"],
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[
    Float[Array, "... ndat"],
    Float[Array, "... ndat"],
    Float[Array, "... ndat"],
    Int[Array, "... ndat"],
]:
    r"""Solve the TOV equations for stars of central pressures ``pcs`` of the EOSs of ``tables``.

    Parameters
    ----------
    tables : Array
        The tables of each EOS from :func:`pack_tables` (geometric units), shape ``(..., 5, n)``.
    pcs : Array
        Central pressures (geometric units), shape ``(..., ndat)`` with the same leading shape as ``tables``.
    rtol, atol : float
        The tolerances of the step-size controller (those of :class:`jesterTOV.tov.gr.GRTOVSolver`).

    Returns
    -------
    tuple
        The masses and radii (geometric units), the Love numbers :math:`k_2`, and the number of steps
        attempted for each star. A star whose integration does not reach the surface has infinite mass and
        radius and a NaN :math:`k_2`, as the diffrax solver gives.

    Notes
    -----
    Under ``jax.vmap`` the batch axes are added to the leading shape, so that any number of vmaps (over
    particles, or in ``jax.lax.map`` chunks) is a single launch of the kernel.
    """
    ensure_registered()
    pcs = jnp.asarray(pcs, jnp.float64)
    tables = jnp.asarray(tables, jnp.float64)
    shape = jax.ShapeDtypeStruct(pcs.shape, jnp.float64)
    call = jax.ffi.ffi_call(
        _TARGET,
        (shape, shape, shape, jax.ShapeDtypeStruct(pcs.shape, jnp.int32)),
        vmap_method="broadcast_all",
    )
    M, R, k2, steps = call(tables, pcs, rtol=np.float64(rtol), atol=np.float64(atol))
    return M, R, k2, steps
