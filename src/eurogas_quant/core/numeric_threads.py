"""One setting for the threads numerical libraries may use: BLAS, OpenMP and the HiGHS solver.

Why this exists
---------------
NumPy's OpenBLAS starts one thread per core for every matrix operation, and HiGHS starts its own
task scheduler with one thread per core on its first solve. On the desk's one PC the API's
request threads, the scheduler, the market-event listener and PostgreSQL already share the
cores, and the desk review of 2026-12-03 measured what that does: the same 519 x 90 SVD of the
full-curve VaR took 3-4 ms single-threaded and 200-1,936 ms with 4 BLAS threads while other work
ran. Nothing set a
limit. One setting now sets every limit:

``EUROGAS_NEXUS_NUMERIC_THREADS`` (default 1)
    :func:`apply_numeric_thread_limits` copies it into ``OPENBLAS_NUM_THREADS``,
    ``OMP_NUM_THREADS``, ``MKL_NUM_THREADS``, ``NUMEXPR_NUM_THREADS`` and
    ``VECLIB_MAXIMUM_THREADS`` with ``os.environ.setdefault``. The package's ``__init__`` calls
    it, so it runs before any module of the package imports NumPy; the BLAS libraries read those
    variables once, when NumPy is first imported, and later changes have no effect. A variable
    the operator set explicitly is left as it is (it wins), and so is the setting in a process
    that imported NumPy before this package (nothing here can change that).

    :func:`highs_threads` is the value every HiGHS model of the process passes as its
    ``threads`` option (``h.setOptionValue("threads", highs_threads())``).

Documented for operators in ``docs/operations/API_SERVING_AND_SHARED_CACHE.md`` ("Numerical
threads"), with the before/after timings that justify the default.

HiGHS keeps one task scheduler per process
------------------------------------------
HiGHS (1.16) starts a process-wide scheduler on the first solve, sized by that solve's
``threads`` option (0, its default, means one thread per core), and a later solve that asks for
any other non-zero count fails at once: ``run()`` returns ``kError`` and the model status stays
``kNotset``, which an engine reads as "no optimal solution". A model that passes 0 always runs,
on whatever scheduler exists. So one model created without the option, solving first, would
make every capped model of the process fail. :func:`highs_threads` therefore starts the
scheduler itself on its first call, with the configured count, by solving a one-variable model;
if a model without the option got there first, it returns 0 for the rest of the process, so the
capped models run on that scheduler rather than fail, and logs that the cap could not apply.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import sys
import threading
from collections.abc import Iterator, MutableMapping
from typing import Any

logger = logging.getLogger(__name__)

NUMERIC_THREADS_ENV = "EUROGAS_NEXUS_NUMERIC_THREADS"
DEFAULT_NUMERIC_THREADS = 1

#: The variables BLAS and OpenMP builds read at load time: OpenBLAS (NumPy's wheels), OpenMP,
#: Intel MKL, numexpr and Apple's Accelerate.
LIBRARY_THREAD_VARIABLES = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

_invalid_values_logged: set[str] = set()
_highs_lock = threading.Lock()
_highs_threads: int | None = None


def parse_numeric_threads(raw: str | None) -> int:
    """Return the thread count ``raw`` states: unset or blank is the default, 1.

    Raises:
        ValueError: when ``raw`` is not a whole number of at least 1.
    """

    text = (raw or "").strip()
    if not text:
        return DEFAULT_NUMERIC_THREADS
    try:
        value = int(text)
    except ValueError:
        raise ValueError(
            f"{NUMERIC_THREADS_ENV}={raw!r} is not a whole number of threads"
        ) from None
    if value < 1:
        raise ValueError(f"{NUMERIC_THREADS_ENV}={raw!r} must be at least 1")
    return value


def numeric_threads(environ: MutableMapping[str, str] | None = None) -> int:
    """Return the configured thread count for numerical libraries (at least 1).

    An invalid value never stops a process: it falls back to the default, 1 (the safe count on
    one PC), and logs a warning once per distinct value.
    """

    source = os.environ if environ is None else environ
    raw = source.get(NUMERIC_THREADS_ENV)
    try:
        return parse_numeric_threads(raw)
    except ValueError as error:
        key = str(raw)
        if key not in _invalid_values_logged:
            _invalid_values_logged.add(key)
            logger.warning("%s; using %d", error, DEFAULT_NUMERIC_THREADS)
        return DEFAULT_NUMERIC_THREADS


def apply_numeric_thread_limits(
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Set each library thread variable the environment does not already set.

    A blank value (``OPENBLAS_NUM_THREADS=`` from an env-file template) counts as not set:
    OpenBLAS reads a blank value as "one thread per core", the opposite of the setting.

    Returns the variables this call set, with their value. Never raises: it runs at package
    import, where a failure would stop every process.
    """

    target = os.environ if environ is None else environ
    value = str(numeric_threads(target))
    applied: dict[str, str] = {}
    for name in LIBRARY_THREAD_VARIABLES:
        if not str(target.get(name) or "").strip():
            target[name] = value
            applied[name] = value
    return applied


def highs_threads() -> int:
    """Return the ``threads`` option every HiGHS model of this process should pass.

    The configured count (:func:`numeric_threads`), or 0 when HiGHS's process-wide scheduler was
    already started with another size by a model that did not pass this option (0 runs on that
    scheduler; see the module docstring). Decided once per process, on the first call.
    """

    global _highs_threads
    if _highs_threads is not None:
        return _highs_threads
    with _highs_lock:
        if _highs_threads is None:
            _highs_threads = _start_highs_scheduler(numeric_threads())
    return _highs_threads


@contextlib.contextmanager
def _stdout_to_stderr() -> Iterator[None]:
    """Point file descriptor 1 at stderr for the block, C-level writes included."""

    try:
        stdout_fd = sys.stdout.fileno()
        stderr_fd = sys.stderr.fileno()
    except (AttributeError, OSError, ValueError):  # a captured or replaced stream: nothing to do
        yield
        return
    sys.stdout.flush()
    saved = os.dup(stdout_fd)
    try:
        os.dup2(stderr_fd, stdout_fd)
        yield
    finally:
        try:
            ctypes.CDLL(None).fflush(None)  # C stdio's buffer, written while redirected
        except (OSError, AttributeError):  # pragma: no cover - no C runtime to flush
            pass
        os.dup2(saved, stdout_fd)
        os.close(saved)


def new_highs(highspy: Any) -> Any:
    """A HiGHS model for this process: silent, and on the process's thread setting.

    Every model is made here, never with ``highspy.Highs()`` directly: the first call starts
    the scheduler (:func:`highs_threads`) and sends HiGHS's start-up banner to stderr.
    """

    threads = highs_threads()
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads", threads)
    return model


def _start_highs_scheduler(threads: int) -> int:
    """Start HiGHS's scheduler with ``threads`` and return the option value models should use."""

    try:
        import highspy
    except ImportError:  # pragma: no cover - highspy is a runtime dependency
        return threads

    # HiGHS prints its banner from C++ onto file descriptor 1 when a process makes its first
    # model, before any option can silence it. This probe is that first model (every model
    # comes from new_highs(), which calls this first), and the banner goes to stderr: stdout
    # stays the machine-readable output of the CLI and ops workers (JSON lines).
    with _stdout_to_stderr():
        probe = highspy.Highs()
    probe.setOptionValue("output_flag", False)
    probe.setOptionValue("threads", threads)
    probe.addCols(1, [0.0], [0.0], [1.0], 0, [], [], [])
    if probe.run() == highspy.HighsStatus.kOk:
        return threads
    logger.warning(
        "HiGHS was already started with another thread count by a model that does not pass "
        "highs_threads(); %s=%d cannot apply to HiGHS in this process, so its models use the "
        "running scheduler",
        NUMERIC_THREADS_ENV,
        threads,
    )
    return 0


def reset_highs_threads_cache() -> None:
    """Forget the decided HiGHS value (for tests that restart HiGHS's scheduler)."""

    global _highs_threads
    with _highs_lock:
        _highs_threads = None
