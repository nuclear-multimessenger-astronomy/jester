"""Tests for the top-level ``compilation_cache_dir`` config option (persistent JAX compilation cache)."""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[2] / "examples/inference/smc_data_tempering/radio"


def _write_config(tmp_path, extra_line):
    import shutil

    shutil.copy(EXAMPLE / "prior.prior", tmp_path / "prior.prior")
    text = "".join(
        line
        for line in (EXAMPLE / "config.yaml").read_text().splitlines(keepends=True)
        if not line.startswith("compilation_cache_dir:")
    )
    (tmp_path / "config.yaml").write_text(extra_line + "\n" + text)
    return tmp_path / "config.yaml"


def test_compilation_cache_dir_defaults_to_none(tmp_path):
    from jesterTOV.inference.config.parser import load_config

    assert load_config(_write_config(tmp_path, "")).compilation_cache_dir is None


def test_relative_compilation_cache_dir_is_relative_to_the_config_file(
    tmp_path, monkeypatch
):
    from jesterTOV.inference.config.parser import load_config

    monkeypatch.chdir("/")
    config = load_config(_write_config(tmp_path, "compilation_cache_dir: jax_cache"))
    assert config.compilation_cache_dir == str((tmp_path / "jax_cache").resolve())


def test_home_in_compilation_cache_dir_is_expanded(tmp_path):
    from jesterTOV.inference.config.parser import load_config

    config = load_config(
        _write_config(tmp_path, "compilation_cache_dir: ~/jester_jax_cache")
    )
    assert config.compilation_cache_dir == str(Path("~/jester_jax_cache").expanduser())


_PROGRAM = textwrap.dedent(
    """
    import sys
    import jax, jax.numpy as jnp
    import equinox as eqx
    from jax import monitoring
    from jesterTOV.inference.run_inference import enable_compilation_cache

    jax.jit(lambda x: x + 1)(jnp.ones(3))  # a compile before the cache is enabled
    hits = []
    monitoring.register_event_listener(lambda event, **kw: hits.append(event) if event.endswith("cache_hits") else None)
    enable_compilation_cache(sys.argv[1])
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    @jax.jit
    def f(x):
        return jnp.sin(x) @ jnp.cos(x).T + 2.0

    f(jnp.ones((7, 7))).block_until_ready()
    # equinox runtime checks now give NaN instead of a host-callback error (which would never be cached)
    out = jax.jit(lambda x: eqx.error_if(x, x > 0, "positive"))(jnp.array(1.0))
    print("HITS", len(hits), "NAN", bool(jnp.isnan(out)))
    """
)


@pytest.mark.slow
def test_enable_compilation_cache_writes_and_then_hits(tmp_path):
    cache = tmp_path / "cache"
    script = tmp_path / "prog.py"
    script.write_text(_PROGRAM)

    def run():
        out = subprocess.run(
            [sys.executable, str(script), str(cache)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        line = [ln for ln in out.splitlines() if ln.startswith("HITS")][-1].split()
        return int(line[1]), line[3] == "True"

    hits_first, nan_first = run()
    assert cache.is_dir() and any(cache.iterdir()), "nothing was written to the cache"
    hits_second, nan_second = run()
    assert nan_first and nan_second
    assert hits_first == 0
    assert hits_second >= 1


def test_enable_compilation_cache_sets_jax_and_equinox(tmp_path):
    import equinox._errors as eqx_errors
    import jax

    from jesterTOV.inference.run_inference import enable_compilation_cache

    old_dir = jax.config.jax_compilation_cache_dir
    old_eqx = eqx_errors.EQX_ON_ERROR
    try:
        enable_compilation_cache(str(tmp_path / "c"))
        assert jax.config.jax_compilation_cache_dir == str(tmp_path / "c")
        assert (tmp_path / "c").is_dir()
        assert eqx_errors.EQX_ON_ERROR == "nan"
    finally:
        from jax.experimental.compilation_cache import compilation_cache as cc

        jax.config.update("jax_compilation_cache_dir", old_dir)
        cc.reset_cache()
        eqx_errors.EQX_ON_ERROR = old_eqx
