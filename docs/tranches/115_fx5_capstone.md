# FX5 — the capstone: an FX book priced, risked, and stressed end to end (the FX arc's close)

**Cowork spec, 2026-12-20.** The FX arc's capstone and close: a **mixed FX book, end to end** — priced
(FX1 GK + FX3 smile), risked (FX4 greeks), and stressed (R3 scenario/P&L), aggregated book-level on the R1
report shape. This is the first full "**serve an FX desk**" demonstration and the proof R1 (representation),
R2 (greeks) and R3 (scenario/P&L) are currency-general end to end. It composes what the arc and the
structural track already built; the only new pricing it may pull is the cross-greek the joint-move explain
needs (below), and only because the capstone is that greek's consumer.

## Target — a product worth having
- A **`Position` across ≥2 currency pairs** holding a **GK vanilla** (FX1) and a **struck option priced off
  the recovered smile** (FX3: vol = `FXSmile.volatility(strike)`, then the GK engine), with **different
  exposures and signs** so additivity is non-degenerate, and a **settled** trade for invariant 6.
- For a named scenario set, the **scenario P&L** (R3.1) and the **attributed explain** (R3.2 — greek terms
  + residual) per scenario, aggregated across the book — reusing **`scenario_report`** (R3.3's report shape,
  `risk/scenario_report.py`) and **`book_risk`** (R2.4/R1), adding no new report machinery.

## The reachable-factor question — settled at step 1, the R3.3 lesson applied
R3.3 found its bump surface did not reach every factor (commodity spot), and the capstone must not *claim* a
shock it cannot run. For FX the surface **does** now reach: the **FX spot** (`fx_spot_bump(pair)`), **each
currency curve independently** (`currency_curve_bump(currency)` — the two-rho bump), the **scalar GK vol**
(`volatility_bump`), and the **valuation date**. It does **not** yet reach a **smile-surface shock** (a
shift of the recovered `FXSmile`'s wings) — there is no smile bump, the FX analogue of R3.3's commodity-spot
gap. So:
- The **live cross term is spot×vol (vanna) on the scalar-vol GK vanilla** — reachable by
  `fx_spot_bump` + `volatility_bump` together, exactly R3.3's vanna route. The joint-move explain is built on
  that, honouring the **T100 expansion-order regime** (`shock ≫ FD-step`, measured per factor).
- A **smile-surface scenario shock is out of scope → `to_go_deeper`** (needs a smile bump; the
  commodity-spot-gap shape, recorded not built). The struck-off-smile leg still responds to the **spot and
  curve** shocks (its forward and strike move), so it is a real book member under stress, just not shocked in
  its own smile wings.

## The one thing the capstone may PULL (obligation-not-form, Code's build-vs-reuse call)
The joint-move explain needs the **cross-greek** of its live cross term. FX4 built delta/gamma/vega and the
two rhos but **deferred vanna/volga**, so a spot×vol explain's second-order term has no analytic greek yet.
**Obligation:** the explain must reach the second-order residual rate on the FX book (oracle 2); if that
requires **FX vanna** (`∂²V/∂S∂σ`) — and for a second-order vol shock, **volga** (`∂²V/∂σ²`) — the capstone
**pulls it**, because the capstone *is* the consumer (not speculation). Equity's `analytic_greeks.py` already
carries vanna/volga, so this is a **rule-of-two** on a shared greek shape — whether to extract a shared
vanna/volga or write the FX ones beside `fx_greeks.py` is **Code's §6 call at build**. If the FX closed
forms are transcribed, they come from the **Wystup greeks section** (§1.2.x) — **open the subsection, do not
cite from the adjacent title** (the T114 lesson: "2.8 Valuation" was not "Greeks"); the spec names the
obligation, the build reads the exact section.

## Oracles (RED-first, §4) — the capstone is a composition, so the anchors are the compositions + the rate
1. **The report's per-scenario P&L equals `scenario_pnl` and its explain equals the R3.2 attribution** —
   exact by construction; these **telescope** (the report forwards those functions), so they are the
   consistency guard, not the anchor.
2. **The correctness anchor — the residual's convergence RATE on the FX book (R3.2's T25 oracle, cross term
   live).** On the mixed FX book under a spot×vol scenario, the explain's residual falls at the second-order
   rate **only if the vanna term is present and correct** — so the capstone proves the *whole FX position's*
   greek set accounts for a joint move. Honour T100 (`shock ≫ step`, per factor); a wrong/absent vanna breaks
   the rate (the R2↔R3 cross-check, now for FX).
3. **Additivity — the book's scenario P&L is the sum of the trades' scenario P&Ls**, each explain term the
   sum of the trades' terms; a dropped/double-counted trade dies **provided the book is non-degenerate**
   (≥2 pairs, different exposures/signs — see premises).
4. **A settled trade contributes ZERO** to every scenario P&L, every explain term, and the residual
   (invariant 6, the standing R-track premise); a settled-ITM FX trade reaches the branch.
5. **The two-rho scenario is live and distinct** — a scenario shocking the domestic curve and one shocking
   the foreign curve move the book through the distinct channels FX4 pinned; a mutation conflating them dies
   at book level (the FX structure, carried into the scenario layer).
6. **The analytic FX book is the rate's home; no MC band needed** — unlike R3.3, an FX book is analytic
   (GK + smile), so the residual rate runs with no sampling noise and the R3.3 "state the MC band" obligation
   does not arise. If the book is deliberately mixed with a non-FX MC trade to exercise that path, the
   band-resolution discipline applies; otherwise state that the book is analytic and the rate is clean.

## Degeneracy premises (§4 / §9)
- **A genuinely mixed book** — ≥2 pairs, a GK vanilla + a struck-off-smile option, **different exposures and
  signs** (additivity (3) is otherwise vacuous — the T92/T33b family), and a **settled-ITM** trade (oracle 4,
  straddling the valuation date and in the money — the T40/F-4.1 shape).
- **A multi-factor scenario** moving spot and the scalar vol together, so the vanna cross term is non-zero
  and oracle 2 tests it; **`r_d ≠ r_f`** carries so the two-rho scenario (5) is non-degenerate.
- **Near-the-money convexity non-trivial** and the **shock in the measured T100 regime** per factor — else
  the second-order rate is indistinguishable from the first.

## Pieces, layer, reuse (anchors GREPPED, 2026-12-20 — all present)
- Reuse `risk/scenario_report.py:scenario_report` (R3.3), `risk/scenario.py` (`scenario_pnl`/`scenario_value`),
  `risk/attribution` (R3.2), `risk/book_risk.py`/`book_greeks.py` + R1 `Position`/`MtMReport`; `risk/fx_greeks.py`
  (delta/gamma/vega/two rhos); `risk/bumps.py` (`fx_spot_bump`, `currency_curve_bump`, `volatility_bump`);
  `models/fx_smile.py` (`recover_smile`, `FXSmile.volatility(strike)` — the struck leg's price-any-strike
  path); the GK vanilla/engine (FX1). Layer **L5** (composition over L1–L4; nothing above imported). `fields`
  ≤5. Any FX vanna/volga pull is L5 beside `fx_greeks.py` or a rule-of-two extraction with equity's.
- The capstone **composes**; it re-derives no reprice or greek it can reuse. Its value is that the *whole FX
  position's* risk explains its P&L, cross term included.

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** unless FX vanna/volga
  are transcribed from Wystup — then that entry gains the §1.2.x citation (and is already `worked-from`).
  Version → next; floor from the collected count; one `CHANGELOG` entry. **Status page:** the FX row's greek
  count rises if vanna/volga land; the 1.0 "risk a position" line is now demonstrated **end to end for an FX
  desk** — the first asset class carried all the way through price + greeks + scenario/P&L.

## After FX5 — the arc closes
Re-audit #13 at the arc close (the 7-tranches / arc-close trigger; T109–T115 the FX arc) is the **track
switch** back to the **structural** track: **R4 (lifecycle / XVA-on-position)** is the queued structural arc,
with **R5 (time-series / VaR — the statistical-oracle tier, the §4 extension)** the last structural column.
The re-audit's register pass should also fold the FX-arc `to_go_deeper` entries (SABR smile interpolation,
the smile-surface scenario shock, multicurrency/quanto cross-pair greeks, Clark's ch 10.7 multicurrency
greeks) and refresh the curated `STATUS.md` scorecard. I write the re-audit #13 scope + the R4 opening at the
arc boundary.

## Out of scope → `to_go_deeper`
- **A smile-surface scenario shock** (a shift of the recovered smile's wings) — needs a smile bump; the
  commodity-spot-gap shape, recorded not built (pulled when a vega-surface stress is wanted).
- **Multicurrency / cross-pair greeks and correlation** (a two-pair trade's cross-gamma) — Clark ch 10, the
  quanto/basket pull; the FX5 book's trades are single-pair, so the cross term is spot×vol, not pair×pair.
- **A named FX stress library** (historical/regulatory sets) — §6/pull; the machinery is the deliverable.
