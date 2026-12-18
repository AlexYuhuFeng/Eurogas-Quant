"""Which compute backend a kernel parity test is really comparing.

``eurogas_quant.compute_kernel`` loads the Rust shared library from
``crates/eurogas-compute/target/{release,debug}`` (or ``EUROGAS_COMPUTE_LIB``) and falls back to
NumPy when none is there. Without a built library a parity test compares NumPy with NumPy and
passes whatever the Rust code does (desk review 2026-12-03).

The ``kernel`` job in ``.github/workflows/ci.yml`` builds the crate and then sets
``EUROGAS_EXPECT_RUST_KERNEL=1``: under that variable a parity test fails unless the Rust library
is the active backend. The variable is read here, by the tests, never by the product.
"""

from __future__ import annotations

import os

from eurogas_quant.compute_kernel import kernel_backend, reset_kernel_cache

EXPECT_RUST_KERNEL_ENV = "EUROGAS_EXPECT_RUST_KERNEL"


def rust_kernel_expected() -> bool:
    """Return True when the environment says the Rust library must be loaded."""

    return os.environ.get(EXPECT_RUST_KERNEL_ENV, "").strip() == "1"


def active_kernel_backend() -> str:
    """Probe the backend afresh and fail when the Rust library is expected but not loaded."""

    reset_kernel_cache()
    backend = kernel_backend()
    assert backend in {"rust_cdylib", "numpy"}
    if rust_kernel_expected():
        assert backend == "rust_cdylib", (
            f"{EXPECT_RUST_KERNEL_ENV}=1 but the compute kernel backend is {backend!r}: the "
            "Rust library was not built or could not be loaded, so a parity test would compare "
            "NumPy with NumPy"
        )
    return backend
