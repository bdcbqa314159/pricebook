# R4.5 — the capstone: a live book over its life (R4's close)

**Cowork spec, 2026-12-26.** The last R4 tranche (`docs/arcs/R4_lifecycle_xva.md`) and the arc's close: a
`Position` advanced through its **life** — settlement (R4.1), an observed fixing (R4.2), an early exercise
(R4.3) — with **XVA-on-position marked at each step** (R4.4), book-level, tying R1–R4. This is the
"**remember, value and risk a position over its life**" demonstration — the structural sibling of the FX5
and R3.3 capstones, one layer up. It composes what R4.1–R4.4 built and adds no new pricing or lifecycle
primitive; its value is that the whole machinery holds across a *sequence* of events.

## Target — a product worth having
- A mixed `Position` (≥2 trades, different exposures/signs, a netting set) carried through a **sequence of
  advance steps** that fire, in order, a **settlement**, a **fixing observation**, and an **early
  exercise**, each under the market supplied at that step (market-as-a-parameter), with the **mark (clean +
  realized cash) and the netting-set CVA/FVA computed at each step** on the book *as it then stands*.
- The deliverable is the **composition over a lived sequence** — `advance`/`exercise`/`total_mark`
  (R4.1–R4.3) and `netting` CVA/FVA (R4.4), threaded across dates — demonstrating the L6 through-line end to
  end: the shell takes the market, the exercise decision and the netting set as **inputs**, and carries the
  remembered state (realized cash, observed fixings, the exercised transition) across the whole life.

## The oracle discipline (structural — composition identities + the lived-state anchor)
1. **The forwarding identities — consistency guards (telescope).** The capstone's per-step mark equals
   `total_mark` and its per-step XVA equals the R4.4 netting CVA/FVA, by construction — so they are the
   guard, not the anchor (a report that merely forwards satisfies them). State them as such.
2. **The correctness anchor — XVA-on-position (and the mark) reflect the LIVED state, not inception.** At
   each step the netting-set CVA/FVA is computed on the book *after* the settlements, fixings and exercises
   so far, so the exposure **shrinks as the book lives** — a settled coupon leaves the exposure, an
   exercised swaption becomes the swap it entered. The mutation to kill is one computing XVA (or the mark)
   on the **inception** book, ignoring the lifecycle state — it is what "risk a position *over its life*"
   means, and it is non-telescoping because the lived book and the inception book give **different**
   exposures (see premises). **Obligation-not-form:** the spec does not pre-commit a whole-life
   *conservation value* — R4.1 showed value is conserved only as a first-order limit across the settlement
   instant, not across a time advance (time value is real) — so the cross-step claim is the **per-step
   composition on the lived state + the telescoping sequence-consistency** (R4.1's re-advance telescopes,
   extended to a *mixed* event sequence), measured, not a single conserved number.
3. **Settled/exercised facts stick across the life (invariant 6 + the lifecycle facts).** A trade settled
   or exercised at an earlier step contributes **zero** to every later step's mark and XVA; a mutation that
   re-animates a settled flow or re-opens an exercise at a later step dies (the R4.1/R4.3 idempotence, now
   across a sequence).
4. **Opening state is preserved through the whole sequence (the 0596 R4 premise).** The book's non-zero
   opening realized cash and observed fixings survive every event — the R4.1-defect shape, now stress-tested
   across settlement *and* fixing *and* exercise in one run.

## Degeneracy premises (§4 / §9 — several live, this being the capstone)
- **A genuinely MIXED, lived sequence** — the life fires **all three** events (a settlement, a fixing, an
  early exercise), each **straddling** its advance so it actually occurs; a single-event run is not a
  capstone (and the F-1.2 systemic-fixture warning: a schedule that never straddles observes/settles
  nothing).
- **The lived book differs from the inception book at the XVA step** — the exposure must *measurably*
  shrink (a settled/exercised trade materially off the book), else oracle 2 is vacuous (the lived-vs-
  inception mutation survives a book whose events don't move the exposure — the τ=1 / "a factor is
  invisible" family).
- **A non-degenerate netting set** — ≥2 trades, offsetting so R4.4's benefit is live, and the trade
  under test **not first** (the §4 twelfth-shape position axis, 0605, carried in by default).
- **Non-zero opening state** (0596) and `r_d ≠ r_f` where rates matter, carried from the arc.

## Pieces, layer, reuse (anchors GREPPED, 2026-12-26 — all present)
- Reuse `shell/lifecycle.py` (`advance`, `exercise`, `total_mark`, `LifecycleBook` — R4.1–R4.3),
  `risk/netting.py` (the netting-set CVA/FVA — R4.4), R1 `Position`/`MtMReport`, the XVA/exposure surface,
  market-as-a-parameter. Layer **L6** (the capstone composes the shell + L5 XVA; nothing above imported;
  the `layers` gate's L6 membership already established at R4.1). `fields` ≤5. The capstone **composes** —
  it re-derives no mark, no exercise decision, no CVA; a per-step entry is `(total_mark(book_t),
  netting_cva(book_t, …))` over the advanced sequence.
- `crosscheck: none — a stateful shell composition over the pure core and the cross-checked XVA surface`.

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (structural;
  oracle = the catalogue + the composition and lived-state identities). Version → next; floor from the
  collected count; one `CHANGELOG` entry. **Status page:** the **R4 roster completes at 5 of 5** — the
  capstone's forecast row flips to built, and the 1.0 "risk a position" line gains its **over-its-life**
  dimension (the last of represent / value / risk-at-an-instant / risk-over-its-life).

## After R4.5 — R4 closes
Re-audit #14 at the arc close (T116–T122 since #13, the cadence/arc-close trigger) is the track switch. R5
(time-series / VaR — the **statistical-oracle tier**, the §4 extension `out_of_method` has held open since
§1) is the last structural column and the one the 1.0 purpose still needs; whether the swing is literature
or repeats structural is ruled at the boundary, but R5 is what remains. I write the re-audit #14 scope and
the R5 opening (including the §4 statistical-oracle-tier ruling that R5 forces) at the arc boundary.
