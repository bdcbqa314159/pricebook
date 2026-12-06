# R3 — scenario / P&L (the third structural arc)

**Cowork arc plan, 2026-12-03.** The next structural arc (Bernardo's track-switch ruling at re-audit #11:
repeat the structural track, FX deferred). R2 built the greeks — the *infinitesimal* sensitivities; R3
builds the two things a desk does with a *finite* market move: **reprice a position under a shocked market
(scenario / stress)**, and **explain a realised P&L as a decomposition (attribution)**. It is the next
column of the 1.0 "risk a position" line, one over from R2.

## Why this is the clean next step, and the closure it gives
R3 is architecture-first (§1 structural arc): its oracle is **the verified catalogue**, not a book. And the
catalogue it anchors against is *exactly what R2 just built* — the analytic greeks are the terms of a P&L
explain, and a full reval through the engines is the truth the explain must converge to. So R3 verifies R2
against the engines and closes the loop: **the greeks were built to explain the P&L, and R3 proves they
do.** Scenario is even simpler — a scenario reprice is an *exact* reprice under a shocked snapshot, so its
oracle is an identity, not a tolerance.

## The oracle discipline for R3 (the catalogue is the oracle)
1. **A scenario is an EXACT reprice — an identity, not an approximation.** `scenario_value = reprice under
   the shocked snapshot`; the scenario P&L `= scenario_value − base_value` by construction. The oracle is
   that the shocked reprice goes through the existing engines unchanged (the catalogue), the shocked
   snapshot is **isolated** (base unmutated — the R2.1 immutability oracle), and composing independent
   single-factor shocks is **order-independent** (and equals the joint shock where the factors do not
   interact; where they do, the difference is the interaction term, asserted, not hidden).
2. **A P&L explain is a DECOMPOSITION IDENTITY plus a convergence RATE** — the structural anchor (T25
   rate-detector). The terms (delta-P&L, gamma-P&L, vega-P&L, theta/carry, rho, …) plus a residual sum to
   the full reval P&L **exactly by construction** (the residual is defined as the remainder), so the
   identity alone is vacuous — a no-op "explain" of all-residual satisfies it. The real oracle is that the
   **residual shrinks at the expected order** as the shock shrinks: a first-order explain (delta/vega/
   theta/rho) leaves an **O(Δ²)** residual; adding the second-order terms (gamma, vanna, volga, cross-gamma
   — all R2) shrinks it to **O(Δ³)**. Halve the shock, the first-order residual quarters, the second-order
   residual eighths — measured, per term, within a stated regime (the greeks and the reval are both exact,
   so the only error is the Taylor truncation, and its rate is the claim).
3. **The greeks R2 built ARE the explain's terms** — so a wrong greek shows as a residual that does **not**
   converge at the right rate (a dropped gamma leaves an O(Δ²) residual where O(Δ³) was claimed). This is
   the cross-check between R2 and R3: the explain is a second, independent exercise of every greek, against
   the full reval rather than against an FD companion.
4. **The standing premises carry** (R2 arc doc): the settled-trade/invariant-6 premise (a settled trade's
   scenario P&L and every explain term are zero); base-vs-shocked must differ at the factor under test; the
   mixed book carries trades with different exposures; each shock in a measured regime.

## The tranche spine (order; ruled per-tranche at build)
- **R3.0 / folded into R3.1 — close the `book_risk` refusal contract** (`to_go_deeper`, ruled 0516):
  `book_risk` is typed `-> BookRisk | PricingFailure` but raises on a non-bumpable handle. R3 reprices
  books under shocks through exactly this path, so the L1→L5 failure-surfacing boundary must be settled
  first: a non-bumpable handle is a *returned* `PricingFailure` (most likely the L1 narrowing raising
  `FactorNotApplicable`, which the risk layer converts uniformly), the L1 narrowing staying loud for a
  genuinely malformed market. The first R3 tranche does this before building on the path.
- **R3.1 — the scenario primitive + a single scenario reprice. DONE (T99, v0.101.0).** A `Scenario` = a
  composable, **finite** market transformation, **L5** (it composes the *model* `Bump`s — vol is a model
  field, not in the snapshot, so a scenario cannot be snapshot-only; ruled 0532). `scenario_value` + the
  scenario P&L. Oracles: exact reprice (identity), composition order-independence (structural, so the
  interaction joint≠sum is the one with teeth — a linearising engine fails it), shocked-snapshot isolation.
  Opened by closing the `book_risk` refusal contract: a non-bumpable curve raises a **new** `CurveNotBumpable`
  sibling of `FactorNotApplicable` (NOT `FactorNotApplicable` itself — `where_applicable` would have caught
  it and returned a silent zero, F-11.6 one function over), single-homed conversion (`refusal_as_value`).
- **R3.2 — P&L attribution (the explain). DONE (T100, v0.102.0).** Decompose a base→new-market P&L into
  greek terms + residual; the identity by construction, the **residual convergence rate** the real oracle —
  measured **first-order O(Δ²) throughout, first+second-order O(Δ³) only while `shock ≫ FD-step`** (below
  it the rate collapses and the residual changes sign: the expansion-order regime-bound clause, §4). A
  dropped/mis-scaled greek breaks the rate (the R2↔R3 cross-check). `Axis` bundles factor+shock+step (§6);
  the step is never derived from the shock (a chord-delta would collapse the residual). This is where R2's
  greek set is proven to explain the move. Carry the
  unexplained residual as a named, reported quantity (never silently folded away).
- **R3.3 — the capstone: a mixed book's scenario + explain report. DONE (T102, v0.104.0).** The "risk a
  book under stress" demo — a `Position` across asset classes, a named shock set, the scenario P&L and the
  attributed explain per factor with the residual, built on R2.4's `book_risk` and the R1 report shape. The
  1.0 "risk a position" line's scenario/P&L box ticked. The capstone **corrected R3.1**: `Scenario.applied_to`
  tolerates a factor a model cannot take **per model** and refuses only when **no trade in the book** accepts
  it (the `book_greek` split since R2.4) — the R3.1 blanket refusal made mixed-book stress impossible, which
  is R3.3's whole subject; reverting dies to 9 tests. The R2→R3 loop closed **at book level**: the mixed
  book's residual falls at the second-order rate with cross terms live (via the reachable **spot×vol/vanna**
  interaction). Two gaps surfaced and parked (`to_go_deeper`, ruled 0542, for re-audit #12 to place): a
  **commodity-spot bump** (the R2.5 commodity cross-gamma is scenario-unreachable — no commodity-spot/leg-vol
  bump exists; new L1 capability, out of a composition capstone's scope); and an **absent-asset typed refusal**
  (shocking an asset a trade's model never carries raises a bare `KeyError` that neither tolerates — must
  become a `CurveNotBumpable`-style typed sibling, tolerated per-trade at L5, loud at the single-trade path).

## Deferred / out of scope (→ `to_go_deeper`, later R-track)
- **A named scenario LIBRARY** (historical stress windows, regulatory stress sets) — §6/pull: do not build
  speculatively; the *machinery* (R3.1) is the deliverable, a specific library is pulled when a desk needs
  those named shocks.
- **Historical / simulated VaR and ES** — these need the **statistical-oracle tier** (§1/`out_of_method`),
  which is R5's question, not R3's. A scenario is a single deterministic reprice; VaR is a distribution over
  many, validated by convergence/backtesting — the §4 extension R5 rules on.
- **Cross-/second-order scenario interaction beyond what the explain needs** — pulled by a product, not
  listed.
- **A commodity-spot/leg-vol/correlation bump + absent-asset typed refusal** — the two T102 capstone gaps,
  parked in `to_go_deeper` (0542); re-audit #12 places them (the typed refusal is small enough to slot
  before FX if the coverage map agrees; the commodity-spot bump rides with the commodity/FX-cross spread
  desk puller, the Kirk-cross-gamma entry from 0500).

## After R3
Re-audit #12 at the arc close is the track switch again — the swing is due to the literature track, and
**FX is the queued literature arc** (the currency-general test of R1+R2+R3). R4 (lifecycle / XVA-on-
position) and R5 (time-series / VaR — the statistical-oracle tier) are the remaining structural columns.
