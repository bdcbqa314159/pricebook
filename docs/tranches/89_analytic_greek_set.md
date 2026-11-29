# T89 — R2.2: the analytic Black greek set (gamma / vega / theta / rho) + the PDE

**Cowork spec, 2026-11-29.** R2.1 built the generic FD greek and anchored *delta* on the analytic `N(d₁)`.
R2.2 completes the first-order **analytic** set for Black — the **exact targets** the FD converges to, faster
than FD, and now cross-checked against the FD companions on the factors each greek perturbs. Plus the one
oracle that ties them together: the **Black–Scholes PDE**.

## Target
The analytic Black greeks — **gamma** (`∂²V/∂S²`), **vega** (`∂V/∂σ`), **theta** (`∂V/∂t`), **rho**
(`∂V/∂r`) — for the equity vanilla, each verified pointwise and each cross-checked against a finite-difference
companion built by extending R2.1's bump primitive to the factor it moves.

## Pieces, layer, reuse
- **The analytic greeks** (with `black_delta`, wherever Black lives) — closed-form derivatives of
  `black_price`, each transcribed from the source in two renderings (§4). **Spot-greeks carry the R2.1
  chain rule** `∂/∂S = ∂/∂F · g` (the forward is affine in spot; `g` from the owning function, not `F/S` —
  ruled 0479(a)); gamma is `∂/∂S` of delta, so `g²` enters, not `(F/S)²`.
- **The bump primitive extended** (R2.1 was spot-only): **vol → vega**, **the curve/rate → rho**, and
  **valuation-date → theta**. Each produces a new frozen snapshot (the immutable-snapshot discipline). The FD
  greek (R2.1) then risks each factor generically.
- **`OptionDirection` Protocol widening** (ruled 0479(b), rule-of-two at the second consumer): `black_gamma`
  and `black_vega` take the Protocol (the greek framework is their second consumer); `_no_arbitrage_limit`
  keeps the enum (it compares identities).

## Oracles (RED-first, §4) — analytic is the target, FD the cross-check, the PDE the tie
1. **Each analytic greek transcribed pointwise** (gamma `= e^{−qT}n(d₁)/(Sσ√T)` form; vega `= S e^{−qT}
   n(d₁)√T`; theta and rho per the source — read the convention, forward vs spot, two renderings). The exact
   target; verified independently, not read back from the FD.
2. **Analytic == FD at the measured rate** (the R2.1 framework, one factor each): halve the bump, the
   analytic-vs-FD error quarters (O(h²) central), **within each factor's measured sound-`h` regime** — vol,
   rate and time each get their *own* regime measured (the T66/T67 per-model discipline, here per factor;
   a `σ`-bump's noise floor is not a spot-bump's). State each boundary.
3. **The Black–Scholes PDE as a CROSS-GREEK requirement** (`θ + ½σ²S²Γ + (r−q)SΔ − rV = 0`) — a requirement
   oracle the finance forces, linking theta/gamma/delta/rho/value. It survives a transcription error any
   single greek shares with its FD, because it constrains them **jointly** — the strongest oracle in the
   tranche, and the reason to build the set together rather than one greek at a time.
4. **Parity per greek:** `Γ_call = Γ_put`, `vega_call = vega_put` (identical); the `θ`/`ρ` call−put relations
   the carry forces — requirement oracles.
5. **Sign/shape sanity:** `Γ > 0`, `vega > 0` for a vanilla; swept non-degenerate.

## Degeneracy premises (§4 / §9, the standing premises)
- Fixtures **near the money** (greeks non-trivial — gamma/vega ≈ 0 deep ITM/OTM is the degenerate zero).
- Each bump size **in its own measured regime** (not inherited from R2.1's spot bump — a `σ`-bump and a
  curve-bump have different noise floors and truncation scales).
- **Theta exercises invariant-6**: bumping `valuation_date` forward can carry a flow across the settlement
  boundary, so the theta fixture is positioned where a day's decay does **not** silently settle a flow unless
  that is the quantity under test (the invariant-6 straddle premise, on the time axis) — and if it does, that
  is a *discrete* theta component (a coupon dropping), distinct from the smooth decay, which the oracle must
  separate.

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green. No `references.md` flip (Black is already
  worked-from; the greeks are its transcribed derivatives).
- Version → **v0.91.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Greeks column advances (delta → + gamma/vega/theta/rho, analytic + FD).
- **If the bump-factor extensions (vol/curve/time) prove heavier than the analytic forms, SPLIT** theta/rho
  (the valuation-date and curve bumps) into their own tranche and keep T89 to gamma/vega — raise it as an
  `Ask:` at build. The analytic forms are one-liners; the bump machinery is where the cost may hide.

## Out of scope (→ R2.3+)
- Greeks of an **MC estimate** (R2.3 — pathwise/LR, `PAGES-2018`; the config-dispatch/real-MC-band ruling).
- **Book-level/bucketed** greeks (R2.4 — delta per curve pillar, vega per vol point, on the R1 `Position`).
- **Second-order cross-greeks** beyond gamma (vanna, volga — R2.5).
