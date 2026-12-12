# FX2 — the delta conventions and the delta↔strike map (Clark ch 3.1–3.3, 3.5)

*(Renumbered 110 → 111 at commit: the `slow`-gate fix Cowork ruled at 0557 took T110, so FX2 is T111.
The spec's content is unchanged.)*

**Cowork spec, 2026-12-12.** The second FX tranche (`docs/fx_arc.md`). FX1 gave the vanilla; FX2 gives the
**market's own quoting language** — the law of many deltas and the delta↔strike conversion — because an FX
vol surface is quoted *in delta*, so nothing downstream (the FX3 smile) can consume a market quote without
turning a delta into a strike. This is the first genuinely FX-specific content with **no equity analogue**.
Source: `CLARK-2011-FX` ch 3 (already `worked-from`).

## Target — a product worth having
- **The law of many deltas** (Clark §3.2): the Black delta expressed in each market convention — **pips
  spot**, **percentage spot (premium-adjusted)**, **pips forward**, **percentage forward**, and **simple**
  delta — plus the FX delta conventions (§3.3) that say which a pair quotes in.
- **The delta↔strike map**: forward (strike → convention delta) and its inverse (a delta quote → the strike),
  the operation the FX3 smile will stand on.
- **The ATM conventions** (§3.5): the **ATMF** strike (= the forward) and the **delta-neutral straddle
  (DNS)** strike, each a closed form.

## The obligation (NOT the formulas — §4 obligation-not-form; Code transcribes Clark ch 3 at build)
The spec names what must be pinned; the build reads each convention's formula from Clark in two renderings
(§4 independence) and reports it. What must hold:
- Each delta convention is a closed form in `(forward, strike, vol, T, the two discount factors)` — pips
  spot is `±DF·N(±d)`-shaped, premium-adjusted scales by the premium, forward deltas drop a discount
  factor; the build pins each pointwise.
- The conversions **invert**: a delta → strike → delta round-trip returns the delta.
- The ATM strikes are the forward (ATMF) and the delta-neutral point (DNS).

## Oracles (RED-first, §4)
1. **Each delta convention — pointwise, both renderings (Clark §3.2).** Transcribe each of the five in `-raw`
   and `-layout` and reconcile; the anchor is each convention's own formula against an independent
   computation (not against `black_delta`, which is verified — though the pips-spot delta *is* `black_delta`
   up to the discount/convention factor, which is the reuse).
2. **The pips↔percentage equivalence — a requirement identity, all strikes (Clark §3.2.6).** The two deltas
   relate by the premium factor; derived from the finance, so it survives a transcription error. Every
   load-bearing convention carries one; this is FX2's.
3. **The premium-adjustment identity — a requirement.** The premium-adjusted delta equals the unadjusted
   minus the premium/spot term; assert the **value** of the adjustment, not merely that it is present and
   signed (the T43 magnitude lesson — an adjustment present but mis-scaled must die).
4. **The delta→strike→delta round-trip — NON-TELESCOPING self-consistency.** Build the forward map (strike →
   delta) and the inverse (delta → strike, a root-find) from **independent code**, so the round-trip is a
   real check and not a par-reprice that telescopes (§4). The inverse's root-find needs its own accuracy
   argument in its regime (§4 "a reference is code too") — assert it resolves the strike to a stated
   tolerance across the delta range, not just at the ATM point.
5. **The ATM strikes, closed form.** ATMF strike `= forward` (exact). DNS strike `= F·exp(½σ²T)`-shaped (the
   strike where the straddle is delta-neutral in the quoted convention) — pin it against the defining
   identity `delta_call(K_DNS) + delta_put(K_DNS) = 0` in that convention, a requirement that survives a
   transcription error.
6. **Invariant 6 does not arise here** (no reprice; these are convention conversions), but the `r_d ≠ r_f`
   premise does — see below.

## Degeneracy premises (§4 / §9) — the FX convention-degeneracy (arc doc, the T13 shape)
- **Premium-adjusted ≠ unadjusted must be SEPARATED by the fixture.** The adjustment vanishes where the
  premium is zero, and the two deltas coincide — so a fixture must use a pair/strike where the premium is
  material, or a mutation dropping the adjustment survives. This is the T13 `τ=1`-separates-two-readings
  shape, in delta space (the arc doc names it).
- **ATMF ≠ DNS must be separated** — they coincide at `σ√T → 0`; the fixture needs a material `σ²T` so the
  `exp(½σ²T)` gap is visible, else a mutation collapsing DNS to ATMF survives.
- **Spot delta ≠ forward delta must be separated** — they differ by the foreign discount factor, which is
  `1` only at `r_f = 0` or `T = 0`; the `r_d ≠ r_f` premise (the forward ≠ spot) carries from FX1 and makes
  the spot/forward distinction load-bearing.

## Pieces, layer, reuse (anchors GREPPED, 2026-12-12 — all present)
- Reuse `models/black.py:black_delta` (the `N(d)` core, L3), `market/fx.py:fx_forward` (L1, the CIP forward),
  the `GarmanKohlhagenModel` (L3) and `FXVanillaOption` (L2).
- **Layer — my lean, Code confirms (§2):** the delta conventions and the delta↔strike map are **model-free
  conversions** (given the forward + vol, no engine inversion, no reprice), which §2 places at **L3** with
  the other model-free parameter machinery. They read the forward (L1) and `black_delta` (L3) and produce
  deltas/strikes; nothing above L3 is imported. If Code sees a cleaner home (a market-convention module at
  the L1/L3 boundary), that is a §2 design call to raise — but L1 cannot be it, since L1 may not import
  `black_delta` (L3), and the conversions need it.
- `fields` ≤5: a convention is likely a small frozen value object (the quote style + what it carries) —
  concrete and frozen, decided at the second consumer (FX3), not generalised now (§6).

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (`CLARK-2011-FX`
  already `worked-from`). Add `crosscheck:` (QuantLib has FX delta conventions) or `crosscheck: none —
  <reason>` per §8. Version → next; floor from the collected count; one `CHANGELOG` entry.

## After FX2
FX3 (the market smile — market strangle/smile strangle/risk reversal, the inversion that stands on FX2's
delta↔strike map), then FX4 (the first non-equity analytic greek set — the coverage-map filler), FX5 (the
capstone). Per `docs/fx_arc.md`.
