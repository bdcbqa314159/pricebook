# FX3 — the market smile: market strangle, risk reversal, and the smile recovery (Clark ch 3.6–3.9)

**Cowork spec, 2026-12-12.** The third FX tranche (`docs/fx_arc.md`). FX2 gave the delta↔strike map;
FX3 gives the thing that map exists for — **recovering a smile from how the market actually quotes it**
(ATM vol + a 25Δ risk-reversal + a 25Δ market strangle), so any struck FX option can be priced off
market data. This is the FX arc's heart and its one genuine **inversion**, which is where I apply the
obligation-not-form commitment from FX2's step-4 (0563): the spec characterises **where the recovery is
well-defined**, never asserts "it recovers." Source: `CLARK-2011-FX` ch 3 (`worked-from`).

## Target — a product worth having
- **The smile recovery:** from a tenor's quotes — `σ_ATM`, the 25Δ **risk reversal** `RR`, and the 25Δ
  **market strangle** `σ_MS` — recover the three-point smile (`σ_25p`, `σ_ATM`, `σ_25c`) and a
  **polynomial-in-delta interpolation** (Clark §3.9) giving a continuous `σ(delta)` / `σ(strike)`.
- The deliverable is the **smile-strangle-from-market-strangle recovery** (Clark §3.7.1) — the inversion
  that turns the market's three numbers into a smile the GK vanilla can price any strike against.

## The distinction the whole tranche turns on (Clark §3.6 vs §3.7)
The **market strangle** is a *price* convention: a single quoted vol `σ_MS` that defines two strikes (via
`σ_ATM + σ_MS`) and a strangle **price** = those two GK vanillas priced at `σ_ATM + σ_MS`. The **smile
strangle** `σ_SS` is a *vol the recovered smile must carry* so that, evaluated at the smile's **own** 25Δ
strikes, it **reprices that market-strangle price**. They are **different objects** — `σ_MS ≠ σ_SS` except
in degenerate cases — and conflating them is the classic FX error. The recovery is: solve for `σ_SS` such
that the smile built from `(σ_ATM, RR, σ_SS)` reprices the market strangle.

## The obligation (NOT the form — §4, and my FX2 commitment pre-empted at step 1)
The recovery is a **root-find for `σ_SS`**, and like FX2's delta→strike map it **may not be globally
well-defined** — a market strangle can be unrepriceable by any smile of this family, or repriceable by
more than one. So the spec names the obligation: **characterise the regime where a unique `σ_SS` exists,
pin the recovery there against the source, and refuse outside it naming which bound** (the refusal-oracle
clause). The build measures the regime and reports it; a measured non-recovery is a **finding, not a
failure**, and the spec does **not** assert "every market strangle recovers." (This is exactly the shape
FX2 hit with invertibility; here it is written as the obligation from the start.)

## Oracles (RED-first, §4)
1. **Clark's WORKED EXAMPLE is the correctness anchor (EURUSD 1Y, §3.6.1/§3.7.1).** Pin the recovered
   `σ_SS` / the 25Δ strikes / the three smile vols against Clark's printed numbers, transcribed in **both
   renderings** (§4 independence). This is the non-telescoping anchor — the source's own numbers, not our
   construction.
2. **The market-strangle reprice round-trip — a CONSISTENCY GUARD, telescoping.** The recovered smile
   reprices the market strangle to its quoted price by **construction** (that is what the root-find
   solves), so it is the guard, not the anchor — state it as such (a no-op "recovery" returning the market
   strangle's own vol would satisfy it). The anchor is (1) and (4).
3. **The RR/BF decomposition — requirement identities with magnitudes (T43).** The risk reversal **skews**:
   `σ_25c − σ_25p = RR` (assert the value, all-strikes). The strangle **convexifies**: the 25Δ average vol
   sits above/below `σ_ATM` by the smile-strangle amount — assert its **magnitude** against an independent
   computation, not merely its sign (the T43 lesson — a convexity present but mis-scaled must die).
4. **Market strangle ≠ smile strangle — the T17 "two different objects" oracle.** On a non-degenerate
   fixture `σ_MS ≠ σ_SS`; a mutation conflating them (returning `σ_MS` as the smile vol, skipping the
   recovery) must die. Pin the gap as measured — small but non-zero — never treat them as one.
5. **Reduction to the flat smile → GK vanilla (FX1), with a companion.** `RR = 0` and `σ_MS = 0` give
   `σ(delta) ≡ σ_ATM` and the recovered smile reprices every strike at the GK flat-vol price (exact
   reduction). It is vacuous alone, so a **companion** exercises `RR ≠ 0` (the smile skews) and `σ_MS ≠ 0`
   (it convexifies) — the recovered smile is provably non-flat.
6. **The recovery's well-definedness regime (obligation, oracle 6).** Measure and assert the regime where
   the `σ_SS` root-find has a unique solution (realistic RR/BF magnitudes), and the **boundary/refusal**
   where it does not — the refusal naming which bound (unrepriceable vs non-unique), reachable named
   surface for the boundary (§4 reachability, the FX2 `premium_adjusted_peak_strike` precedent).

## Degeneracy premises (§4 / §9)
- **`RR ≠ 0` and `σ_MS ≠ 0`** — else the smile is flat and the recovery is the trivial reduction only; the
  skew/convexity oracles go vacuous (the degenerate-zero family).
- **`σ_MS ≠ σ_SS` must be visible** — a fixture where they coincide hides the conflation mutation (oracle 4).
- **The 25Δ strikes are non-degenerate** — they come from FX2's `strike_from_delta` (the market-convention
  branch, premium-adjusted where the pair uses it), so the FX2 convention-degeneracy premises carry.
- **`r_d ≠ r_f`** carries from FX1/FX2 (the forward ≠ spot).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-12 — all present)
- Reuse `models/fx_delta.py` (`strike_from_delta`, `fx_delta`, `dns_strike`, `FXDeltaConvention`,
  `FXForwardTerms` — the 25Δ strikes the smile is quoted at), `models/black.py:black_price` (repricing the
  strangle), `market/fx.py:fx_forward`, the `GarmanKohlhagenModel` and `FXVanillaOption`.
- **The interpolation is NEW** — `models/smile.py` carries the equity/rates smile *models* (T71), not a
  delta-space interpolator, so FX3 builds the **polynomial-in-delta** interpolation (Clark §3.9) fresh.
  SABR interpolation (§3.10) → `to_go_deeper` (pulled if a desk needs it; §6, not built speculatively).
- **Layer — my lean L3, Code confirms (§2 caveat).** The recovery is a **model-free calibration** (market
  quotes → smile parameters) that can reprice the strangle via `black_price` **directly** — so L3, as FX2.
  **But §2's engine-inversion rule applies:** if Code finds it cleaner to reprice through the GK **engine**
  `price()`, that makes the recovery an **engine-inverting calibrator → L4** (the JY-to-a-floor-strip
  precedent). State which at build; my lean is the direct `black_price` path at L3, consistent with FX2.
- `fields` ≤5: the recovered smile is a small frozen value object (the three vols + the forward terms, or
  the polynomial coefficients) — concrete and frozen, generalised only at FX4/FX5 if a second consumer
  wants it (§6).

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (`CLARK-2011-FX`
  already `worked-from`). `crosscheck:` target (QuantLib FX smile / `BlackVolSurface`) or `crosscheck:
  none — <reason>` per §8. Version → next; floor from the collected count; one `CHANGELOG` entry.

## After FX3
FX4 (the first non-equity analytic greek set — the coverage-map filler: FX delta/gamma/vega and the **two
rhos**, reusing R2.1's generic FD greek as the currency-general test of R2's framework), then FX5 (the
capstone — a mixed FX book risked and stressed, R1–R3 currency-general end to end). Per `docs/fx_arc.md`.
