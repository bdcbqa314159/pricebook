# T93 — R2.5: second-order greeks and the risk-a-book capstone (closing R2)

**Cowork spec, 2026-12-02.** The last R2 tranche. It adds the second-order greeks the first-order set
could not reach — **cross-gamma** (the mixed partial across two underlyings) and the vol second-orders
**vanna/volga** — and then the piece the whole arc was for: a **mixed book's full greek report**, the
"risk a *position*" line of the 1.0 purpose made concrete. On merge, R2 closes → re-audit #11 → FX.

## Target
- **Cross-gamma** `∂²V/∂F_i∂F_j` of the **commodity spread** (two correlated underlyings), analytic +
  the mixed four-point FD companion.
- **Vanna** `∂²V/∂S∂σ` and **volga** `∂²V/∂σ²` of the equity vanilla under Black, analytic + FD.
- **The capstone: `book_risk(position, model)`** — a mixed `Position`'s complete greek report (delta,
  gamma, vega, theta, rho, key-rate buckets, cross-gamma where two underlyings meet), each banded,
  built on R2.4's `book_greek` and the R1 `MtMReport` shape. The end-to-end "risk a book" demonstration.

## The anchors (verified at spec time — the §10 reuse-anchor grep)
- **Cross-gamma has an EXACT closed form.** `engine/commodity_spread.py` prices the Margrabe case
  (`K=0`) **exactly** as `df·black_price(F1, F2, σ_M²T, call)` (`CLARK-2014` 2.9.1), so `∂²V/∂F1∂F2` is
  a closed-form derivative of Black — the exact target the mixed FD converges to. `CommoditySpreadModel`
  carries `ρ` as a model parameter (`|ρ|≤1` refused not clamped), and **ρ enters the cross-gamma
  non-trivially** — so this is the one second-order greek genuinely **non-degenerate in correlation**
  (contrast T79's timer, where ρ was near-invisible; here it is load-bearing, and the fixture must
  exercise it).
- **Vanna/volga are analytic Black one-liners** (derivatives of `black_price`), like gamma/vega — the
  R2.2 shape, carrying the R2.1 chain rule where the spot reaches through the forward (`g`, not `F/S`).
  Not yet in `risk/analytic_greeks.py` (confirmed — delta/gamma/vega/theta/rho only).
- **Build on** R2.4 `book_greek`/`bumped_pillar`, R2.2 `analytic_greeks`, R1 `Position`/`MtMReport`.

## Oracles (RED-first, §4)
1. **Each analytic second-order greek transcribed pointwise** (vanna, volga, cross-gamma — two renderings
   per §4). The exact targets, verified independently, not read back from the FD.
2. **The mixed-partial SYMMETRY — the requirement the calculus forces** (the strongest cross-gamma
   oracle, surviving a transcription error the analytic and FD might share): `∂²V/∂F1∂F2 = ∂²V/∂F2∂F1`.
   The four-point FD stencil `[V(+,+) − V(+,−) − V(−,+) + V(−,−)]/(4h₁h₂)` must equal its transpose, and
   must equal the analytic cross-gamma.
3. **The two-ways cross-checks for vanna/volga — requirement oracles the calculus forces**: `vanna =
   ∂vega/∂S = ∂delta/∂σ` (compute both mixed partials by FD and assert they agree *and* both match the
   analytic vanna); `volga = ∂vega/∂σ`. These survive a shared transcription error because they come
   from the definition, not the source value.
4. **Analytic == FD at each factor's OWN measured O(h²) regime** (the per-factor discipline): the
   cross-gamma's two-dimensional stencil and the vanna/volga bumps each get their own sound-`h` regime
   measured and stated.
5. **Cross-gamma is NON-DEGENERATE in ρ** — a mutation dropping the correlation term moves the
   cross-gamma measurably, because the fixture carries `ρ≠0` and two genuinely distinct legs (the
   degeneracy premise: `ρ=0` or identical legs collapse the cross term — the T79-inverse, here ρ is
   seen, so assert it).
6. **The capstone report:** book second-order = Σ trade second-order (**additivity**, the T92 oracle one
   order up); the full report's total **reconciles** (telescopes to `value`, the `MMtMReport`-shape
   guard, not the test); each greek **banded** (MC trades carry the paired-path SE, R2.3/R2.4). A
   mutation dropping a trade from one greek's row dies on additivity; a settled trade contributes **0**
   to every row (invariant 6).

## Degeneracy premises (§4 / §9 — the standing premises)
- **Near the money** — second-order greeks (gamma, vanna, volga, cross-gamma) vanish deep ITM/OTM; the
  degenerate zero where the convergence is vacuous.
- **Cross-gamma: `ρ≠0` and two DISTINCT legs** — `ρ=0` zeroes the cross term and identical/perfectly-
  correlated legs collapse the spread; either makes a dropped-correlation mutant invisible (oracle 5's
  premise, asserted).
- **The capstone's mixed book carries trades exercising EACH greek, with DIFFERENT values** — a uniform
  book hides an aggregation bug (the T92 single-element / uniform-population degeneracy), and a book
  missing a two-underlying trade cannot exercise cross-gamma at book level.
- **Each bump in its own measured regime** — the 2-D cross-gamma stencil's noise floor is not a 1-D
  bump's (subtraction cancellation is worse for a four-point stencil); measure it.

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green (L5, on the engine + R1 representation).
- **`references.md`:** cross-gamma cites `CLARK-2014` (already worked-from, the Margrabe source); the
  analytic vanna/volga are Black's own derivatives (Black already worked-from). **No flip**, and
  `PAGES-2018` stays `in-hand` (0492).
- Version → **v0.95.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Greeks column completes — `cross_gamma` and the capstone `book_risk` move to
  **built**; R2's structural column is full, and the 1.0 scorecard's "**Risk** a position" line can be
  ticked for the asset classes the book spans.
- `slow`: the capstone report reprices a mixed book for many greeks, and the 2-D cross-gamma stencil is
  four repricings per point; the MC trades carry paths. **Measure CI, not local** (§9). Lossless-first
  (share one draw set across a trade's greeks — the OI-5 pattern); if it tips, a ledgered
  `slow-test-exempt` with a named removal trigger — **do not trim the mixed-partial symmetry sweep or
  the ρ-non-degeneracy oracle**, they are load-bearing.

## Split guidance (raise as an `Ask:` at build)
If the capstone report proves heavier than the second-order greeks — the realistic risk — **split**:
keep T93 to cross-gamma + vanna/volga (the second-order set, closing the *greek* roster), and make the
**mixed-book `book_risk` capstone its own tranche T94**. The second-order greeks are analytic one-liners
with closed-form anchors; the capstone is where the integration cost hides (every greek, every trade,
banded, reconciling). The "risk a book" demonstration deserves room rather than being cramped to fit a
clock — and R2 closes cleanly either way (at the capstone, whichever tranche carries it).

## Out of scope (→ re-audit #11 / FX / R-track)
- **Vega per vol point** (deferred 0496 — framework-proven, factor-gated; pulled by a surface-reading
  book, likely the FX arc). In `to_go_deeper`, not here.
- **AAD / adjoint** second-order greeks (`SAVINE`, not held) — the speed pull for a large book.
- **Scenario/stress** (R3), lifecycle (R4), VaR/time-series (R5 statistical-oracle tier) — the structural
  track past R2, picked at re-audit #11's switch (the swing is to FX, the literature arc, first).
