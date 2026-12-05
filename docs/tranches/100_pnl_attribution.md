# T100 — R3.2: P&L attribution (the explain) — where R2's greeks are proven to explain a move

**Cowork spec, 2026-12-05.** R3.1 built the scenario reprice (the *realised* P&L of a finite shock, exact
by full reval). R3.2 **explains** that P&L: decompose it into the greek-predicted contributions plus an
unexplained residual, and verify — by the residual's **convergence rate** — that R2's greek set actually
accounts for the move. This is the tranche that closes the R2→R3 loop: the greeks were built as the terms
of a P&L expansion, and here the full reval is the truth they must converge to.

## Target
- **A P&L attribution of a scenario** (a base→shocked move): the realised P&L (`scenario_pnl`, the full
  reval, R3.1) decomposed into **first-order terms** — delta·Δspot, vega·Δσ, theta·Δt, rho·Δcurve — and,
  at second order, the convexity terms (gamma·½Δspot², vanna·ΔspotΔσ, volga·½Δσ², cross-gamma for a
  two-underlying trade) — plus a named **residual** = realised − Σ(terms).
- The decomposition is on the R1 `Position` (book-level, summing trade attributions), reusing R2's analytic
  greeks as the terms and R3.1's `scenario_value` as the truth.

## The oracle obligation (NOT a pre-committed rate — §4 mechanism-axis, learned at T99)
The spec names *what must be pinned*, not the number: **the residual must shrink at the order the expansion
predicts, and a greek that is wrong must break that rate.** The build measures the actual orders and
regimes and reports them; a measured order that contradicts the expectation is a finding, not a failure.
What I expect (for the build to confirm or correct):
- A **first-order** explain (delta/vega/theta/rho only) leaves a residual that is **one order higher** in
  the shock than the explained part — halving the shock shrinks the residual faster than the P&L.
- Adding the **second-order** terms shrinks the residual **one order further** — the convexity is what the
  first-order residual was made of.
The *claim* is the **rate** (the T25 detector), not a single shock's residual size.

## Oracles (RED-first, §4)
1. **The decomposition IDENTITY — exact by construction, a consistency guard only.** Σ(terms) + residual =
   realised P&L to ~1e-12. This **telescopes** (the residual is defined as the remainder), so it is the
   guard, not the correctness anchor — a no-op "all residual" explain satisfies it. State it as the guard.
2. **The residual CONVERGENCE RATE — the correctness anchor (T25).** Over a **measured** shock regime,
   the first-order residual falls at the predicted order and the first+second-order residual at one order
   higher; assert the *rate* (the ratio as the shock halves), not a value. **State the regime per the
   expansion order** (T66/T67 discipline): too-small a shock and the residual is dominated by the
   greek/reval numerical floor, not truncation (the measurable-above-noise rule); too-large and the next
   dropped order intrudes. A companion asserts the rate **degrades** outside the regime, so the regime is
   measured, not assumed.
3. **A WRONG greek breaks the rate — the R2↔R3 cross-check and the discriminating oracle.** A mutation
   dropping (or mis-scaling) gamma leaves a residual that stays at the first-order rate where the
   second-order rate was claimed; dropping delta corrupts the first-order rate itself. This is what makes
   the explain a real test of R2's greeks against the full reval, independent of R2's own FD companions —
   the identity (1) cannot see it, the rate (2) can.
4. **Each term's VALUE, pointwise — not just its presence/sign (T43 magnitude lesson).** delta-P&L equals
   `delta × Δspot` against an independent computation, vega-P&L equals `vega × Δσ`, etc. — so a term that
   is present and correctly signed but mis-scaled (a dropped chain-rule factor) is caught, not just a
   dropped term.
5. **A settled trade contributes ZERO to every term and the residual** (invariant 6, the standing R-track
   premise): a settled-ITM trade in the book leaves the attribution unchanged; zero is the guard speaking.
6. **The exact-priced book is the rate's home; the MC case defers to the band.** Run the convergence-rate
   oracle on an **analytic** book, so the residual is pure Taylor truncation with no sampling noise. For an
   MC-priced book the realised reval carries the R2.3 paired-path SE, so the residual's rate is only
   resolvable above that band — assert that the suite **states** this (the band-resolution discipline), and
   keep the rate claim on the exact book.

## Degeneracy premises (§4 / §9)
- **The book EXERCISES each greek** — near-the-money, so gamma/vega/vanna/volga are non-trivial; a deep
  ITM/OTM book has ~zero convexity and the second-order rate is indistinguishable from the first (the
  degenerate-zero).
- **Material second-order exposure for oracle 2's O(Δ³) half** — a convex book, or the second-order rate
  cannot be separated from the first at the tested shocks.
- **The shock range sits in the measured truncation regime** — not the numerical floor (where the residual
  is greek/reval noise), not so large the next order intrudes. Measured per expansion order, stated.
- **A two-underlying trade for the cross-gamma term** — else cross-gamma is structurally absent and its
  attribution term is a vacuous zero.

## Pieces, layer, reuse (anchors GREPPED — all present)
- Reuse `risk/analytic_greeks.py` (the full first- and second-order greek set), `risk/scenario.py`
  (`scenario_pnl`/`scenario_value` — the realised truth), R1 `Position`/`book_risk`. Layer **L5** (consumes
  greeks + the scenario reval; nothing above imported). `fields` ≤5 — the attribution result is a vector of
  named terms + the residual; if it wants a value object, keep it concrete/frozen.
- The attribution reads the shock magnitudes from the `Scenario` and the greeks from the base model — it
  does not re-derive either; a term is `greek(base) × shock_magnitude`.

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** — structural arc,
  oracle = the catalogue + the decomposition identity and the T25 rate; not a new source.
- Version → **v0.102.0** (hold `0.x` through R5). Floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Scenario / P&L (R3) column advances — the attribution/explain its next entry.
- `slow`: the rate oracle reprices the book at several shock sizes (a halving sequence) — on an analytic
  book that is cheap; **measure CI, not local** (§9), and the new PR/`main` tier applies (a heavy rate
  fixture, if any, is `--fast`-skippable only as one named file tied to a ledger entry, never a list).

## Out of scope (→ R3.3)
- **The mixed-book scenario + explain capstone** (R3.3 — the "risk a book under stress" demo end to end).
- **A named scenario / stress library** (§6/pull — the machinery is the deliverable).
- **Carry/roll separated from market P&L** beyond the theta term the expansion already carries — a fuller
  carry/roll decomposition is a later pull if a desk needs it, recorded not built.
