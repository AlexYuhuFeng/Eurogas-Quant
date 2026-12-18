# Eurogas Quant

The calculation engines of the Eurogas suite, as a pure Python package (`eurogas_quant`) with an
optional native Rust kernel:

- gas storage valuation: intrinsic, rolling intrinsic (HiGHS LP), least-squares Monte Carlo;
- LNG cargo scheduling: berth, speed, boil-off and carbon as a MILP;
- the whole-book optimiser across supplies, routes, stores and deliveries;
- risk: curve VaR and expected shortfall, margin stress, capital and credit;
- P&L explain.

No database, network or web code: callers pass plain values in and get immutable results back.
Eurogas Nexus, the desk's core platform, depends on a pinned release.

The engines are moving here from Eurogas Nexus in steps (Eurogas-Nexus issue #236). Moved so
far: the shared vocabulary (`eurogas_quant.ontology`: markets, currencies, quantities), gas days
and returns (`eurogas_quant.market`, with the unit conversions), financing arithmetic
(`eurogas_quant.economics`), margin stress, capital and credit, curve VaR and the fundamental
stress (`eurogas_quant.risk`), P&L explain (`eurogas_quant.portfolio`), the optimisation engines
(`eurogas_quant.optimization`: storage intrinsic and LSMC, nomination, network flow, joint and
whole-book), the LNG domain (`eurogas_quant.lng`: voyage, cargo economics, disruption, the
scheduling MILP), their pure inputs (`eurogas_quant.valuation`, `eurogas_quant.pricing`,
`eurogas_quant.tariffs`, `eurogas_quant.fundamentals` and `eurogas_quant.research`), HiGHS and
BLAS thread control (`eurogas_quant.core`) and the native compute kernel
(`eurogas_quant.compute_kernel`, with its Rust crate in `crates/eurogas-compute`). The wheel is
pure Python and runs without the kernel, falling back to NumPy; the sdist carries the kernel's
source for builders, who compile it and point `EUROGAS_COMPUTE_LIB` at the library.

## Releases

Release on version bump: when `main` carries a version (`pyproject.toml`) with no release yet,
CI tests it, builds the wheel and sdist, proves the wheel installs on its own, attests their
build provenance and publishes GitHub Release `vX.Y.Z` with `SHA256SUMS`
(`.github/workflows/release.yml`). Merging a pull request that raises the version is the
decision to release; a released version is never rebuilt. Eurogas Nexus pins a release by the
wheel's URL and hash. Actions are pinned to commit SHAs and kept current by Dependabot.

## Development

```bash
python -m pip install -e ".[dev]"
ruff check . && pytest -q
```

Code health is a ratchet (`tests/test_code_health.py`): no function may exceed 300 lines and no
file 1,500. The two functions already over the limit are grandfathered at their current lengths,
so they can only shrink; when one drops below 300 lines its entry must be removed.

Python 3.13. See `AGENTS.md` for the rules every change follows. Proprietary; see `LICENSE`.
