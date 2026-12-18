# Eurogas Quant: rules for agents

Eurogas Quant is the calculation engines of the Eurogas suite: storage valuation (intrinsic,
rolling intrinsic, LSMC), LNG scheduling (MILP), the whole-book optimiser, risk (VaR/ES, margin
stress, capital and credit), P&L explain, and the native Rust kernel. Eurogas Nexus (core: data,
orchestration, screens, ETRM integration) depends on a pinned release of it. Rule numbers are
cited from code and tests; keep them stable.

1. This file is the only instruction file for agents. Work items and specs are GitHub issues
   (the extraction plan: Eurogas-Nexus issue #236); history is git and pull requests.
2. A rule a machine can check is a test or lint, not prose.
3. Pure: no database, ORM, HTTP, web framework or network import anywhere in `src/`
   (`tests/test_purity.py`). Inputs and outputs are plain values and immutable dataclasses; the
   caller loads data and persists results.
4. Deterministic: the same inputs give the same result, to the bit where a golden test pins it.
   A change to a golden result outside its tolerance stops for the owner's decision.
5. The Rust kernel and the NumPy path give the same result (parity tests in CI, edge cases
   included); the package works without the kernel.
6. No big-bang rewrite; engines arrive from Eurogas Nexus one step at a time with their tests.
7. Commercial-use dependencies only; no dataset, model or API whose terms exclude commercial use.
8. Advisory only: an engine proposes, a person decides; nothing here executes, orders, nominates
   or settles.
9. Never commit secrets, licensed market data, the firm's private names (its ETRM product, its
   counterparties) or real business parameters; samples use invented names and say so.
10. Every change is reviewed and green in CI before it reaches `main`.
