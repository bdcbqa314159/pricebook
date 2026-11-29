# T88 — R2.1: the finite-difference greek framework (+ the first analytic-anchored delta)

**Cowork spec, 2026-11-29.** R2 opens. The generic way to risk *any* priceable: perturb a market factor in
the frozen snapshot, reprice, difference — a finite-difference greek over the existing 45 engines without
touching one. Anchored, where a closed form exists, by the **analytic** greek it must converge to. First
greek: **delta** of an equity vanilla under Black.

## Target
- A **bump primitive** `bumped(snapshot, factor, size) → snapshot'` (a new frozen snapshot with one factor
  shifted — the R1.5 scenario machinery formalised; the snapshot is immutable, so a bump is a new one).
- `finite_difference_greek(priceable, factor, size) → sensitivity` — **central** difference by default
  (`[price(+h) − price(−h)] / 2h`), over `price()`/`trade_value`.
- The first concrete greek: **delta of a `EuropeanEquityOption` under `EquityBlackModel`**, by bumping the
  equity spot/forward.

## Layer
The bump primitive is **L1** (it produces a new L1 `MarketSnapshot`). The FD-greek engine is **L5** (RISK —
it consumes `price()` and a `Priceable`). `acyclic`/`layers` green; dependencies point DOWN.

## Oracles (RED-first, §4) — the catalogue is the oracle
1. **The analytic Black delta, transcribed pointwise** (`Δ_call = e^{−qT}N(d₁)` — read the convention from the
   tree's Black, forward vs spot, in two renderings per §4): the **exact target**. Verify it independently
   (its own reference), not read back from the FD.
2. **FD → analytic at the central-difference O(h²) RATE** (the T25 rate-detector — the structural-track
   anchor the charter names): halve the bump `h`, the FD-vs-analytic error **quarters**. Assert the *rate*,
   not one bump size — a greek converging at the wrong rate (a one-sided scheme mislabelled central, a factor
   slipped) is invisible to a single `h`. **Measure the sound-`h` regime** (too-small `h` → FD subtraction
   noise dominates — "a reference is code too" / measurable-above-noise, T11; too-large → the O(h²) truncation
   shows), and assert the rate *within* it, the boundary stated not assumed (the T66/T67 regime-per-model
   discipline, here per bump).
3. **Put-call parity on delta** (`Δ_call − Δ_put = e^{−qT}`) — a requirement oracle, survives a transcription
   error the analytic and FD might share.
4. **The bump is ISOLATED** — `bumped()` returns a new snapshot; the base is **unmutated** (the immutable-
   snapshot guarantee, R1.5's scenario-isolation oracle, here on the greek path). A mutation leaking the bump
   into the base dies.
5. **Sign/bound sanity** — a call's delta ∈ (0, e^{−qT}); monotone in spot — swept non-degenerate.

## Degeneracy premises (§4 / §9, the standing premises)
- The delta fixture is at a strike where **delta is non-trivial** (near the money, not deep ITM/OTM where
  Δ≈e^{−qT} or ≈0 and the convergence is vacuous — the degenerate-fixture family).
- The bump size sits **in the measured O(h²) regime** — not so small FD noise dominates (the subtraction-
  cancellation floor), not so large the rate is lost. State the regime; a single `h` outside it reads as a
  rate failure or as noise.
- Registered **test-pricer** fixtures where exactness is wanted (the R1 premise); a real analytic Black for
  the convergence anchor.

## Provenance / gates
- Provenance headers (`stock: none` — architecture-first; `source: CLAUDE.md §2 L5 risk / the analytic Black
  greek`; `oracle:`; `slice: T88`). No `references.md` flip (the analytic delta is our own transcription of
  Black, already a held/worked-from source for the price). `fields` ≤5; `acyclic`/`layers` green.
- Version → **v0.90.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** a new **Greeks** roster opens (the scoreboard's second structural column) — delta (FD +
  analytic, equity/Black) its first entry; the generated greeks row (which already counts `sensitivities.py`'s
  MC greeks) now gains the FD framework.

## Out of scope (→ R2.2+)
- The analytic greek **set** (gamma/vega/theta/rho — R2.2) beyond the one delta needed to anchor the FD here.
- Greeks of an **MC estimate** (R2.3 — pathwise/LR, `PAGES-2018`; the config-aware-dispatch / real-MC-band
  ruling lands there).
- Bumping **other factors** (vol → vega, curve → rho) beyond the equity spot — R2.1 proves the framework on
  one factor; the others are R2.2's analytic set + their FD companions.
- Book-level/bucketed greeks (R2.4), second-order (R2.5).
