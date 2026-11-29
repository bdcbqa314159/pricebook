# T90 — R2.2b: theta, rho, and the Black–Scholes PDE (completing the first-order greek set)

**Cowork spec, 2026-11-30.** The split half of R2.2 (ruled 0482/0483): theta and rho, whose analytic forms —
unlike gamma/vega — are **not** one-liners in this tree's market, because the rate enters three channels and
time moves the settlement boundary. Completing them closes the first-order set and unlocks the set's
strongest, joint oracle: the **PDE**.

## Target
- **Rho** — `∂V/∂(parallel curve shift)`, the **total** across all three channels the rate enters (ruled
  below), analytic + its curve-bump FD companion.
- **Theta** — `∂V/∂t`, the one-day decay, analytic + its valuation-date-bump FD companion.
- **The Black–Scholes PDE** as the set's capstone cross-greek oracle.

## The two definitions to RULE (not inherit — the reason for the split)
- **Rho is the TOTAL curve-rho.** In this tree the rate enters the **discount factor**, the **forward**, and
  the **PV of every cash dividend**, so `∂V/∂r` is the sum of all three channels — the derivative of a
  **parallel shift of the zero curve**, not a single-channel discount-rho. State this in the docstring; the
  analytic form is the three-term sum, and a one-term "textbook rho" is the degenerate flat-curve/no-dividend
  case (assert it reduces to that when the dividends are zero and the curve flat — the reduction anchor).
- **Theta separates SMOOTH decay from DISCRETE settlement.** Moving `valuation_date` forward by a day is a
  smooth decay **unless** a flow settles that day (invariant-6), which is a discontinuous jump, not theta. The
  theta oracle measures the **smooth** component on a fixture where no flow settles in the bump window; a
  **separate** oracle exercises a flow settling across the bump and asserts the discrete drop is the flow's
  own value (the invariant-6 straddle premise on the time axis — my R2.2 flag, now its own test).

## Pieces, layer, reuse
- The analytic theta/rho (with the greek set, wherever Black's greeks live) — transcribed in two renderings
  (§4), carrying the R2.1 chain-rule structure where the rate/time reach through the forward.
- **The curve bump** (`model` perturbation, per the ratified `(model, size) → model` shape, 0483(1)): a
  **parallel shift of the zero curve** → a new model. **Its own isolation oracle (your 0481 flag):** the
  bumped curve differs from the base by **exactly the shift at every pillar** and its interpolation/shape is
  **unchanged** — a bump that rebuilt the curve from the wrong representation (changing the interpolation,
  not just the level) dies here.
- **The valuation-date bump:** a new model whose `market.valuation_date` moves and **every curve's
  `TimeMeasure` re-anchors** to the new date (T86 showed `CreditModel` refuses a model whose curves disagree
  with its date — so a naive single-field edit fails; the bump must re-anchor). Its isolation oracle: the
  re-anchored curves price the *same* undiscounted forwards, only the horizon shortening.

## Oracles (RED-first, §4)
1. **Analytic theta and rho transcribed pointwise**; each with its **reduction** (rho → textbook rho at flat
   curve + no dividend; theta → Black theta at no settlement in the window) + a non-degenerate companion.
2. **Analytic == FD at each factor's OWN measured regime** (curve-bump and date-bump regimes measured
   separately — a curve shift's noise floor is not a vol bump's, the per-factor discipline).
3. **The Black–Scholes PDE — the set's strongest oracle** (`θ + ½σ²S²Γ + (r−q)SΔ − rV = 0`): it constrains
   **theta, gamma, delta and value jointly**, so it survives a transcription error any single greek shares
   with its FD. This is the capstone — it is why the set was built together, and it cannot be asserted until
   theta closes it here.
4. **The curve-bump and date-bump ISOLATION oracles** above (shape-preserving shift; re-anchored horizon).
5. **Parity / sign:** the `θ`/`ρ` call−put relations the carry forces; `ρ` sign; swept non-degenerate.

## Degeneracy premises (§4 / §9)
- **Non-flat curve + a cash dividend** in the rho fixture (else the three channels collapse and the total-rho
  is indistinguishable from the one-term textbook form — the degenerate case wearing a validity-regime's
  clothes).
- The theta fixture's bump window is positioned deliberately: the smooth-theta fixture has **no** flow
  settling in it; the discrete-theta companion has **exactly one**, in the money (the invariant-6 straddle
  premise on the time axis — straddle necessary, ITM sufficient).
- Each bump in its own measured sound-`h` regime.

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green. No `references.md` flip.
- Version → **v0.92.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Greeks column completes the first-order set (delta/gamma/vega/theta/rho, analytic + FD)
  + the PDE.
- `slow`: the curve and date bumps reprice a book per `h` per greek; **measure CI, not local** (the §9 rule),
  and if it tips, the lossless-first/exemption discipline — the PDE region is load-bearing, do not trim it.

## Out of scope (→ R2.3+)
- Greeks of an **MC estimate** (R2.3 — pathwise/LR, `PAGES-2018`; the config-dispatch/real-MC-band ruling).
- **Book-level/bucketed** greeks (R2.4); **second-order cross** (vanna/volga, R2.5).
- **Bucketed (per-pillar) rho** — a parallel shift is total rho; the key-rate/per-pillar decomposition is R2.4.
