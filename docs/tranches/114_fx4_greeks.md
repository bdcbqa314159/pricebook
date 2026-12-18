# FX4 — the first non-equity analytic greek set (the coverage-map filler)

*(Renumbered 113 → 114 at commit: the gates/`slow` tranche Cowork ruled at 0571 took T113.
Content unchanged.)*

**Cowork spec, 2026-12-15.** The fourth FX tranche (`docs/fx_arc.md`), and the one re-audit #12's coverage
map named: greeks are **equity-only** in `STATUS.md`, so the 1.0 line "risk a position *for the asset
classes a desk trades*" is unmet on the greek axis. FX4 builds the GK vanilla's analytic greeks and, by
reusing R2.1's generic FD greek **unchanged** as their companion, proves R2's greek *framework* is
asset-class-general, not equity-shaped. Source: `CLARK-2011-FX` ch 2 (`worked-from`).

## Target — a product worth having
- The analytic greeks of the GK vanilla: **delta** (∂V/∂S), **gamma** (∂²V/∂S²), **vega** (∂V/∂σ),
  **theta** (∂V/∂t), and — the FX-specific structure — the **two rhos**: **∂V/∂r_d** (domestic, the curve
  that discounts) and **∂V/∂r_f** (foreign, the curve that enters the forward). Distinct channels, which
  the equity single-rho cannot test.
- The deliverable is the greek set **and** the proof that R2's framework (bump → reprice → FD, analytic vs
  FD at a measured rate) carries to a two-rate instrument untouched.

## Oracles (RED-first, §4) — obligation, not form
1. **Each analytic greek vs the R2.1 generic FD companion — reused UNCHANGED (the currency-general test of
   R2).** `risk/finite_difference.py:finite_difference_greek` differences the GK vanilla through `price()`;
   the analytic closed form is the exact target and FD → analytic at the **measured rate** (the R2/T25
   pattern). That the R2.1 FD machinery works on an FX priceable **without modification** is the tranche's
   structural anchor — the thing that proves the framework is not equity-shaped. **Honour the T100
   expansion-order regime for gamma** (the second-order greek): `shock ≫ FD-step`, the step never derived
   from the shock.
2. **The GK greek closed forms, pointwise (both renderings, Clark ch 2).** The spot delta carries the
   **foreign** discount factor (the FX adjustment to `black_delta` — a pips *spot* delta is `DF_f · N(d₊)`,
   not bare `N(d₊)`); gamma and vega adjust likewise. Reuse `models/black.py` `black_delta`/`black_gamma`/
   `black_vega` (L3) and apply the two-rate adjustment; transcribe the adjustment, not `black_*` (verified
   since T5).
3. **The DUAL-RHO requirement — the FX-specific oracle, no equity analogue.** `∂V/∂r_d` and `∂V/∂r_f` move
   the price through **distinct** channels (r_d discounts; r_f enters the forward via CIP), so they are two
   different numbers from **independent bumps of the two currency curves**. Assert both against their FD
   companions, and assert they are distinct — a mutation **conflating** them (one rho for both) or
   **dropping** the foreign one must die. This is the greek that proves R2's framework handles a multi-rate
   instrument; `r_d ≠ r_f` is load-bearing here (see premises).
4. **Convention-consistency with FX2 — a cross-tranche oracle.** The analytic ∂V/∂S spot delta must agree
   with FX2's **pips-spot** `fx_delta` (`models/fx_delta.py`), computed by independent code each side — a
   cross-check on FX2 as much as FX4 (the FX1→FX2→FX4 chain the arc keeps earning).
5. **Put–call parity on the greeks — a requirement.** `delta_C − delta_P`, `rho_C − rho_P`, `gamma_C −
   gamma_P = 0`, etc., equal the parity relation differentiated — derived from the finance, survives a
   transcription error.
6. **Invariant 6** — a settled option's greeks are the PV-0 regime (the standing R-track premise); the
   fixture straddles the valuation date, ITM, as in FX1.

## Degeneracy premises (§4 / §9)
- **`r_d ≠ r_f`, load-bearing for the two rhos.** At equal rates the two curves are indistinguishable and a
  mutation conflating or dropping a rho survives — the FX τ=1-family member, carried from FX1/FX2.
- **The FD step in the measured regime, not derived from the shock** (R2's discipline; the T100
  expansion-order regime for gamma). Near-the-money so gamma/vega are non-trivial; a non-unit notional.
- **The two currency curves differ non-trivially** so an independent bump of each produces a different
  price move (the dual-rho oracle is otherwise vacuous).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-15 — all present)
- **Layer L5** (risk/), mirroring R2's `analytic_greeks.py` (`equity_option_delta/vega/rho` the shape).
  Reuse `finite_difference_greek` (R2.1) **unchanged** — its working on an FX priceable is oracle 1.
- Reuse `models/black.py` `black_delta`/`black_gamma`/`black_vega` (L3, with the two-rate adjustment),
  `market/fx.py:fx_forward`, the GK vanilla/engine, and FX2's `fx_delta` (the convention-consistency check).
- **The two rhos need a per-currency curve bump.** `risk/bumps.py:curve_bump(model, size)` bumps a single
  discount curve; FX4 needs to bump the **domestic** and the **foreign** curve **independently** (keyed by
  currency). Whether that is a new `currency` parameter on `curve_bump` or a sibling is **Code's §6 call at
  build** — the obligation is two independent single-currency curve bumps, not the mechanism.
- `fields` ≤5; vanna/volga are **out of scope → FX5/`to_go_deeper`** (smile greeks need the vol to move with
  spot/strike — the recovered smile's dynamics, not the GK flat-vol greeks FX4 builds).

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (`CLARK-2011-FX`
  already `worked-from`). `crosscheck:` (QuantLib GK greeks) or `crosscheck: none — <reason>` per §8.
  Version → next; floor from the collected count; one `CHANGELOG` entry. **Status page:** the detected
  greek column should now show a **non-equity** row (FX) — the coverage-map gap the arc exists to close.

## After FX4
FX5 — the capstone: a mixed FX book (a GK vanilla + a struck option off the FX3 smile) risked (FX4 greeks,
incl. the smile's vanna/volga) and **stressed** (R3's scenario/P&L, now with a spot shock, a vol-surface
shock, and a **two-rate** curve shock a single-rate book never exercised). The "risk an FX position" demo,
and the proof R1–R3 are currency-general end to end. Per `docs/fx_arc.md`.
