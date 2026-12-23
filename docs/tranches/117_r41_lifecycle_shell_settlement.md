# R4.1 — the lifecycle shell primitive + settlement (L6 opens; value conservation the anchor)

*(Renumbered 116 → 117 at commit: T116 was re-audit #13's remediation, merged at v0.118.0.
Content unchanged.)*

**Cowork spec, 2026-12-23.** The first R4 tranche (`docs/arcs/R4_lifecycle_xva.md`), and the first **L6**
work in the project: the stateful shell the §0 "functional core, imperative shell" has always promised.
Structural arc — oracle = the verified catalogue, not a book. This tranche opens the layer and does the one
lifecycle event that defines it: **settlement**, the moment a position stops being a pure reprice and starts
to **remember**.

## Target — a product worth having
- A **stateful lifecycle book** (name Code's) holding an R1 `Position`, a **valuation date**, and a
  **realized-cash** account it accumulates, with an **`advance(to: date)`** that **settles** every cashflow
  due on/before the new valuation date: the flow leaves the clean mark (where invariant 6 excludes it) and
  its amount enters realized cash, which the shell **remembers**.
- The deliverable is the layer and the discipline (§2): **L6 remembers, never computes** — the shell holds
  state and calls the L4 engine for the mark; it never prices anything itself, and nothing below L6 imports
  it. The position's total mark becomes **realized cash + clean mark**, where before it was the clean mark
  alone.

## The oracle discipline (structural — identities against the pure reprice)
1. **VALUE CONSERVATION across the settlement instant — the correctness anchor.** At the pay date the
   discount factor is 1, so the flow's clean-mark PV equals its cash amount; settlement moves exactly that
   amount from the clean mark into realized cash, and the **total (realized + clean) is unchanged across the
   instant**. This is non-vacuous and non-telescoping: a mutation that debits the mark but mis-credits
   realized cash (or drops one side) breaks conservation, where a single-reprice invariant-6 check could
   not see it (invariant 6 only *excludes* the flow — it has no realized-cash side to conserve against).
   **Obligation, not form:** the spec names "value is conserved across the settle"; the build measures the
   exact identity and its tolerance (an absolute band against the notional scale, §4 — the conserved
   difference *is* zero, so a relative band is vacuous, the T55 lesson).
2. **The composition identity — a consistency guard (telescopes).** Advancing the shell to *t* and marking
   the clean book equals marking at *t* with the settled flows historical (invariant 6 made stateful). It
   telescopes (both route through `is_historical`), so it is the guard; the anchor is (1). **State that it
   is NOT value conservation across a time *advance*** — advancing past a pay date correctly introduces time
   value (realized cash is held nominal; the remaining mark is PV at the later date), so conservation is the
   **instantaneous** identity at the pay date, not an identity across the advance. Pin the instant, not the
   interval.
3. **The shell remembers, and re-advancing is idempotent (§3 lifted to L6).** A settled flow stays settled;
   advancing to the same date twice, or re-marking, is reproducible and changes nothing — the no-mutation /
   referential-transparency discipline, now at the shell: each step's state is immutable, so a reprice at
   step *t* is the same every time. A mutation making `advance` double-credit a flow on a second call dies
   here.

## Degeneracy premises (§4 / §9)
- **A flow that STRADDLES the advance** — due strictly between the old and the new valuation date — else
  nothing settles and the whole oracle is vacuous (the invariant-6 / T40 straddle premise, now the shell's
  founding fixture; and the systemic-fixture-convention warning, F-1.2's family: a shell fixture that begins
  *at* the first pay date never settles anything).
- **A non-zero flow and a non-zero clean mark**, so conservation is a real `a = a` across a non-trivial
  split, not `0 = 0` (the degenerate-zero family).
- **Multiple flows across one advance**, so a per-flow settle loop is exercised (not a single-flow
  degenerate path — the T30 duplicated-guard / single-period family).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-23 — all present)
- **Layer L6 — NEW.** The shell module (a new `src/pricebook/shell/` or the charter's L6 home — Code's §2
  placement) imports L4 (the engine / `value()`), L2 (`Position`/`Trade`/`MtMReport`), L1 (the snapshot) and
  L0 (`is_historical`, `Money`); **nothing imports it** (`verify.py acyclic`/`layers` — L6 is the top, and
  the `layers` gate gains its first L6 member). Realized cash is `Money` (the currency-mixing guard is the
  backstop — realized cash in one currency per the R1 netting ruling; a cross-currency realized account is
  `to_go_deeper`, the FX5 precedent).
- Reuse `products/position.py` (`Position`/`Trade`), `products/mtm_report.py` (`MtMReport` — the clean-mark
  shape to extend with realized cash), `engine/pricing_request.py:value` (the pure mark),
  `foundation/time_measure.py:is_historical` (the settle predicate), `foundation/money.py` (`Money` +
  the mixing guard). `fields` ≤5 — the shell state (position, valuation date, realized cash) is a small
  frozen value object per step, concrete and frozen (§6); `advance` returns a **new** state, never mutates.

## Provenance / gates
- Provenance headers on the new L6 module; `acyclic`/`layers`/`fields` green (the `layers` gate's first L6
  entry — confirm it accepts L6 importing down and rejects any import of L6). **No `references.md` change**
  (structural; oracle = the catalogue + the conservation identity). `crosscheck: none — a stateful shell over
  the pure core, no new numerics` per §8 (the mark is the engine's, already cross-checked). Version → next;
  floor from the collected count; one `CHANGELOG` entry. **Status page:** the spine's **L6 row begins** —
  the first stateful layer, the 1.0 "risk a position *over its life*" dimension opening.

## After R4.1
R4.2 (fixing observation — a remembered fixing), R4.3 (exercise / early termination), R4.4 (XVA-on-position
— netting-set CVA/FVA), R4.5 (the capstone — a live book over its life). Per `docs/arcs/R4_lifecycle_xva.md`.
