# T102 — R3.3: the mixed-book scenario + explain capstone (R3's close)

**Cowork spec, 2026-12-06.** The R3 capstone and the arc's close: a **mixed book under stress, end to
end** — a `Position` across asset classes, a named set of scenarios, and for each the scenario P&L (R3.1)
*and* the attributed explain (R3.2) with its residual, aggregated book-level. This is the "risk a book"
demonstration — the 1.0 scorecard's scenario/P&L box, built by composing what R3.1/R3.2/R2.4 already
proved, on a book realistic enough that the cross terms and the aggregation are exercised, not a toy.

## Target
- **A `scenario_report(request, scenarios)`** (name Code's): for a mixed `Position` and a set of named
  `Scenario`s, produce per scenario the **scenario P&L** (R3.1) and the **P&L explain** (R3.2 — greek terms
  + residual), aggregated across the book (the R1 `MtMReport`/`book_risk` report shape).
- The deliverable is the **composition**, on a genuinely mixed book — it reuses R3.1/R3.2/R2.4 and adds no
  new pricing or greek; the tranche's value is that the whole position's risk explains its P&L, cross
  terms included.

## Pieces, layer, reuse (anchors to GREP at build — Cowork verified present)
- Reuse `risk/scenario.py` (`scenario_pnl`/`scenario_value`), `risk/attribution` (R3.2, the explain),
  `risk/book_risk.py` + R1 `Position`/`MtMReport`. Layer **L5**; nothing above imported; `fields` ≤5 (the
  report is a mapping scenario → (pnl, explain); a value object if it wants one, concrete/frozen).
- The report **composes**; it does not re-derive a reprice or a greek. A per-scenario entry is
  `(scenario_pnl(request, s), attribution(request, s))`.

## Oracles (RED-first, §4) — the capstone is a composition, so the anchors are the compositions + the rate
1. **The report's per-scenario P&L equals `scenario_pnl` and its explain equals the R3.2 attribution** —
   exact, by construction. These **telescope** (the report calls those functions), so they are the
   consistency guard, not the correctness anchor — a report that merely forwards satisfies them.
2. **The correctness anchor — the residual's convergence RATE on the MIXED book (R3.2's T25 oracle, now
   with the cross terms live).** On a book holding a two-underlying trade and a multi-factor shock, the
   explain's residual converges at the second-order rate **only if the cross-gamma term is present and
   correct** — so the capstone proves the *whole position's* greek set (including cross-gamma, the R2.5
   term that a single-trade explain never exercises) accounts for a joint move. **Honour the T100
   expansion-order regime clause (§4): the second-order rate needs `shock ≫ FD-step`, measured per factor**
   — do not re-test below the step and read "verified" off FD noise.
3. **Additivity — the book's scenario P&L is the sum of the trades' scenario P&Ls**, and the book explain's
   each term is the sum of the trades' terms (greeks and P&L are additive); a mutation dropping or
   double-counting a trade dies here **provided the book is non-degenerate** (trades with different
   exposures — see premises).
4. **A settled trade contributes ZERO** to every scenario P&L and every explain term and the residual
   (invariant 6, the standing R-track premise); a settled-ITM fixture reaches the branch.
5. **The MC-priced trade's band — stated, not faked.** A book with an MC-priced trade carries the
   R2.3/R2.4 paired-path SE on its scenario P&L; the **rate** oracle (2) runs on an **analytic** sub-book
   (pure truncation, no sampling noise), and the suite **states** that the MC part's residual is resolvable
   only above its band — the band-resolution discipline, not an MC rate claim.
   *(RULED 0542, finding 2: the analytic rate book and the MC band book are TWO fixtures, not one mixed
   book — `assignment` is keyed by product type, so an analytic and an MC model cannot both price trades of
   one type in one book, and oracle 5 never needed co-residence: (i) is oracle 2 on an analytic book, (ii)
   is an MC book carrying the SE + the stated band. The co-residence clause in the degeneracy premises is
   dropped. A per-trade model override is NOT pulled — one test fixture is rule-of-one; Code's tripwire test
   is the re-open trigger when a genuine second MC model lands.)*

## Degeneracy premises (§4 / §9 — several live at once, this being the capstone)
- **A GENUINELY mixed book** — ≥2 asset classes and **trades with different exposures and signs** (so
  additivity (3) catches a dropped/doubled trade — a uniform book hides it, the T92/T33b family). *(RULED
  0542: the original premise named a two-underlying trade for cross-gamma and ≥1 analytic + ≥1 MC in the
  same book. Both are restated: the commodity cross-gamma term `spread_cross_gamma` (R2.5, commodity-spread
  only) is **scenario-unreachable** — no commodity-spot bump exists — so the live cross term is the reachable
  **spot×vol (vanna)** on the equity option, which proves the joint move; the commodity cross-gamma gap is
  parked in `to_go_deeper` (finding 3). The analytic-and-MC-in-one-book premise is dropped per oracle 5
  above — two fixtures, not co-residence, finding 2.)*
- **A multi-factor shock set** — at least one scenario moving ≥2 interacting factors (spot×vol), so the
  cross terms in the explain are non-zero and oracle 2 tests them.
- **Near-the-money convexity non-trivial** and **the shock range in the measured truncation regime** per
  factor (T100) — else the second-order rate is indistinguishable from the first.
- **A settled-ITM trade** for oracle 4.

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (structural;
  oracle = the catalogue + composition identities + the T25 rate). Version → **v0.104.0** (hold `0.x`
  through R5). Floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Scenario / P&L (R3) column completes — the mixed-book report its capstone entry;
  the 1.0 scorecard's "**Risk** a position → scenario/stress + P&L attribution" box can be ticked (greeks
  were R2; this closes the scenario/P&L half).
- `slow`: the rate oracle reprices the mixed book at a halving shock sequence; the MC trade adds paths.
  **Measure CI, not local** (§9); the PR/`main` tier applies (a heavy capstone fixture is `--fast`-skippable
  only as one named file tied to a ledger entry, never a list).

## After T102 — R3 closes
Re-audit #12 at the arc close (7 tranches since #11: T94→T102, the structural R3 work — the cadence/arc-
close trigger), and the **track switch**: R3 delivered representation + full greeks + scenario/P&L, so the
swing is due to the **literature track — FX**, the currency-general test of everything R1–R3 built, the one
untouched asset class. R4 (lifecycle / XVA-on-position) and R5 (time-series / VaR — the statistical-oracle
tier) remain the structural columns after FX. I write the re-audit #12 scope + the FX source decision
(Bernardo's interest + the source to work from) at the arc boundary.

## Out of scope
- **A named stress library** (historical/regulatory sets) — §6/pull; the machinery is the deliverable.
- **VaR / ES** — the statistical-oracle tier (R5), not R3.
- **Per-pillar / per-vol-point bucketed scenario attribution** — the key-rate decomposition is R2.4's
  bucketing composed with the explain; pulled only if a desk needs the per-bucket scenario view.
