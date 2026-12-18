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

The engines are moving here from Eurogas Nexus in steps (Eurogas-Nexus issue #236).

## Development

```bash
python -m pip install -e ".[dev]"
ruff check . && pytest -q
```

Python 3.13. See `AGENTS.md` for the rules every change follows. Proprietary; see `LICENSE`.
