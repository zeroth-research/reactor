"""Fixtures shared by the test modules."""

import shutil

import pytest

from reactor.lean.project.lake_cache import LAKE_CACHE_ENV, held_packages, lake_cache
from reactor.lean.project.scaffold import REACTLIB_ENV, reactlib_checkout


@pytest.fixture
def lake():
    """Skips the test unless `lake` can build a project here: with `lake` on
    the PATH, against the Lake package cache `$REACTOR_LAKE_CACHE`, which
    holds Mathlib, and with ReactLib, from the checkout `$REACTLIB` or held
    by the cache. Without a cache, a first build would fetch and compile
    Mathlib, for about an hour."""
    if shutil.which("lake") is None:
        pytest.skip("no `lake` on PATH")
    cache = lake_cache()
    if cache is None:
        pytest.skip(f"no Lake package cache: set ${LAKE_CACHE_ENV}")
    if reactlib_checkout() is None and "ReactLib" not in held_packages(cache, ())[1]:
        pytest.skip(
            f"no ReactLib: set ${REACTLIB_ENV} to a ReactLib checkout, or "
            f"build against a cache that holds it",
        )
