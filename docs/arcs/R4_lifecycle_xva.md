# R4 — lifecycle / XVA-on-position (the fourth structural arc; L6 opens)

**Cowork arc plan, 2026-12-23.** The structural track resumes after the FX literature swing (re-audit #13's
track switch, Bernardo not redirecting). R4 is where the position starts to **remember**: it opens **L6
(lifecycle / shell)** — the first stateful layer, the "imperative shell" §0 promised around the pure
functional core (L0–L5) that every arc so far has built. And it lifts XVA from the **single trade** (the
T25–T29 XVA arc) to the **position / netting set**.

## Why this is the clean next step, and the discipline L6 must hold
Everything to date is referentially transparent: `price(product, model)` is pure, the snapshot is frozen,
"today" is `model.market.valuation_date` (§3). R4 adds the one thing that cannot be pure — **time passing**
— and the charter already reserved its shape (§2): **L6 remembers, never computes.** The shell holds the
book's state as it advances through lifecycle events (a due cashflow settles, a fixing is observed, an
option exercises, a notional amortises); **pricing stays a pure L4 reprice of the current state.** The shell
is a thin imperative layer over the functional core, not a second pricing path — so the statelessness
validation (§9's parallel suite) still holds for everything below L6, and the shell's own discipline is
that each step's state is **immutable** (a reprice at step *t* is reproducible; §3's no-mutation lifted to
the shell).

**Market-as-a-parameter — RULED at R4.1 build (0591), and it shapes every R4 tranche.** `advance(book, to,
market)` takes the market **as of where the book is going** — the caller supplies the snapshot at *t*, the
shell never re-anchors a curve. This is not a design choice but a **§2 + §0 consequence**: re-deriving
market data to a new valuation date *is* computing, which §2 forbids at L6, and §0's provider-agnostic
contract says the library does not own market-data construction — the provider supplies "the market at *t*."
So every lifecycle step is **"advance to *t* under the market at *t*"**: the shell contributes the remembered
**state** (realized cash, observed fixings, exercise history), never the market. **Generalised at R4.3 (0599) into the L6 through-line: the shell takes the engine's
COMPUTED quantities as INPUTS — the market (R4.1), the exercise decision (R4.3), and the exposure/CVA
(R4.4 to come) — and contributes only REMEMBERED STATE (realized cash, observed fixings, the transitions
it has recorded). Anything the shell would have to *compute* is an input instead; anything it *remembers*
is its own. That single line is what keeps L6 "remembers, never computes."** *(Found at build: moving
`valuation_date` while keeping the curves made `df(pay) = 0.990185` not 1, and conservation failed by the
carry — the shell cannot fix that without computing.)*

**It also completes the 1.0 "risk a position" line in the one dimension still missing: over its LIFE.**
R1–R3 represent, value and risk a position *at an instant*; R4 is the position *through time* — and
XVA-on-position (CVA/FVA on a live netting set, not a single trade) is the book-level credit/funding risk a
desk actually carries.

## The oracle discipline for R4 (structural arc — oracle = the verified catalogue)
1. **A lifecycle transition is an IDENTITY against a pure reprice — and the sharp one is VALUE
   CONSERVATION.** Advancing the shell to date *t* and marking **equals** marking at *t* with the events
   applied, by construction. The non-vacuous anchor is conservation: when a cashflow **settles**, value
   moves from the clean mark into a **realized-cash** account the shell remembers, and the *total*
   (realized + clean mark) is unchanged across the settlement instant — a mutation that drops the flow from
   one side but not the other breaks conservation. invariant 6 (a flow on/before `valuation_date` is PV 0)
   is the *single-reprice* version of settlement; R4 makes it **stateful** — the flow does not vanish, it
   becomes remembered cash.
2. **Exercise / early termination = the engine's decision + the post-event book identity.** An exercised
   option is replaced by its exercise value (cash or the underlying), and the post-exercise book reprices
   to that value — the exercise policy is already in the catalogue (the Hull-White Bermudan), so R4 composes
   it, it does not re-derive it.
3. **XVA-on-position: exact REDUCTION + the netting-benefit REQUIREMENT.** Netting-set CVA/FVA reduces to
   the single-trade CVA (T25–T29) at a **one-trade set** — exact by construction, so it needs a companion:
   a **two-trade offsetting set** where netting reduces exposure, pinned by the requirement **netted EPE ≤
   Σ standalone EPEs** (the netting benefit — derived from the finance, survives a transcription error).
   Reuses `ExposureProfile`/`mc_exposure_cva`/`SimulatedExposure` and the collateralised capstone (T58).
4. **The standing premises carry** — invariant 6 (now the stateful version), the settled/zero premise, a
   non-degenerate book (trades with different exposures/signs), each shock/step in a measured regime.
5. **R4 standing premise — a lifecycle fixture holds NON-ZERO OPENING remembered-state before the event
   (ruled 0596, R4.2).** A shell test must advance a book that already holds realized cash *and* observed
   fixings, so any lifecycle step that must **preserve** prior state (not discard or overwrite it) is
   exercised. R4.1 shipped a silent-value-loss defect — `advance` set `realized = settled`, discarding a
   book's opening cash — invisible because **every** R4.1 fixture (and its sweep) opened at zero cash: the
   degeneracy was in the fixtures' shared *shape*, the F-1.2 systemic-convention family in L6's first
   tranche. This is the R4 analogue of the straddle premise: a shell event that transforms state is only
   tested against a book whose state is non-trivial to begin with.

## The tranche spine (order; ruled per-tranche at build)
- **R4.1 — the lifecycle shell primitive + settlement. DONE (T117, v0.119.x).** Conservation is a
  first-order limit, not an exact identity (invariant 6 excludes the flow at the pay date — obligation-not-form
  caught it); `advance(book, to, market)` market-as-a-parameter. A shipped defect (advance discarded opening
  cash) was found at R4.2 and fixed. Open **L6**: a stateful book
  that advances its valuation date, settling due cashflows into a **realized-cash** account it remembers.
  The oracle is **value conservation** across a settle (realized + clean mark conserved to the notional's
  scale) plus the composition identity (advance-then-mark = mark-at-*t*-with-the-flow-historical, invariant
  6 made stateful). Reuses R1 `Position`/`MtMReport` + `is_historical`; the shell imports the engine, never
  the reverse.
- **R4.2 — fixing observation. DONE (T119, v0.120.0).** The shell observes a reset at its date and overlays
  it on later marks (past→observed, future→projected); the fixing surprise gives the anchor teeth. A floating fixing observed at its fixing date is **remembered**, so a later
  reprice reads the observed fixing, not a projected one. Oracle: the observed-fixing reprice equals the
  snapshot carrying that fixing in `market.fixing_series` (reuse); the "remember a fixing" lifecycle event.
- **R4.3 — exercise / early termination. DONE (T120, v0.121.0).** Decision-as-an-input (the shell is
  told the engine's `ExerciseDecision` and refuses a false one — faithfulness by TYPE), the book transitions
  the exercised option into the swap it entered, preserving cash/fixings. Routes 2/3 (holdable HW Bermudan /
  vocabulary bridge) → `to_go_deeper`.
- **R4.3 (original line) — exercise / early termination.** An option/Bermudan exercised transitions to its exercise value;
  oracle = the engine's exercise value + the post-exercise book identity (reuse the Hull-White Bermudan).
- **R4.4 — XVA-on-position (netting-set CVA/FVA). DONE (T121, v0.122.0).** The EPE of the *sum*, the
  netting benefit `CVA_netted ≤ Σ standalone` a requirement, the netting set an input the aggregation may not
  choose. The FVA followed the netted CVA in *two opposing channels* (mark-netting down, CVA-netting up) —
  oracle asserts the decomposition, not a direction (obligation-not-form, 5th). Third consumer of the
  input-vs-remembered line.
- **R4.4 (original) — XVA-on-position (netting-set CVA/FVA).** Lift the single-trade XVA to a netting set over the
  book's exposure; oracle = the single-trade reduction (exact) + the netting-benefit requirement. Reuses the
  whole XVA/exposure surface.
- **R4.5 — the capstone: a live book over its life. DONE (T122, v0.123.0 — R4 CLOSES at 5 of 5).** Mark +
  netting CVA/FVA at every step on the LIVED book; **exposure-as-a-parameter** (L5 computes, L6 selects) the
  §2 through-line's fourth consumer. "Shrinks as it lives" is NOT a law (an exercise can raise exposure by
  weakening the netting) — anchor is every step materially below inception. FVA funds the **clean mark**, not
  the total. Observing a fixing moves the mark, not the exposure. A book advanced through settlements, a fixing, and an
  exercise, with XVA-on-position marked at each step — "remember, value and risk a position over its life,"
  tying R1–R4. The structural analogue of the FX5 capstone, one layer up.

## Deferred / out of scope (→ `to_go_deeper`, later)
- **A full event-driven lifecycle engine** (corporate actions, novations, compression) — the machinery is
  the deliverable, a specific event library is pulled when a product needs it (§6).
- **Collateral/margin dynamics over time** (VM/IM calls as lifecycle events) — reuses the CSA collateral
  surface; pulled when a collateralised book's *path* is the target, not its snapshot.
- **Historical / simulated VaR** stays **R5** (the statistical-oracle tier, the §4 extension) — R4 is
  deterministic lifecycle + MC exposure, not a distribution over many repricings validated by backtesting.

## After R4
Re-audit #14 at the arc close is the track switch again — and the swing is due to the **literature** track,
but **R5 (time-series / VaR)** is the last *structural* column and the one the 1.0 purpose still needs, so
the coverage map may well repeat structural. Ruled at the boundary. R5 is where the statistical-oracle tier
§1/`out_of_method` has held open becomes a real §4 ruling.
