# Re-audit #14 — the R4 lifecycle / XVA-on-position arc close (the fourth STRUCTURAL-arc re-audit)

**Trigger:** the **R4 arc close** (T117–T122; R4.1 settlement → R4.2 remembered fixing → R4.3 early
exercise → R4.4 netting-set CVA/FVA → R4.5 the live-book capstone, 5 of 5). The 11-tranche cadence also
stands (T116 remediation–T122 since #13 at T115/remediated T116), but arc-close fires first, as every time.
**Tree:** `main` at v0.123.0, floor 3846, R4 complete. **Scope set by Cowork here;** passes (1) oracle
power and (2) consistency/duplication are **Code's execution** from a `git worktree` at current `main`
(§9 independence — *not* `git archive`, whose missing `.git` collapsed the tracked-file gates at an earlier
re-audit; `PYTHONPATH` on the worktree's `src`, per the #13 harness note); (3) register accuracy and (4)
charter staleness + the track switch are **Cowork's** and are below.

Re-audits #10/#11/#12 were R1/R2/R3; #13 was the FX literature swing. **#14 is a structural-arc re-audit
again** — so the sweep targets the *existing verified catalogue* as the oracle (§1's architecture-first
track), not a book's closed forms. And R4 is the arc that **opened L6, the first stateful layer**, so the
one thing this re-audit must probe that no prior one could is whether the **L6 through-line holds under
mutation**: the shell takes the engine's computed quantities as inputs and contributes only remembered
state — *L5 computes, L6 selects* (§2, promoted this arc). A mutation that makes the shell **compute** a
quantity it should have been handed is the signature defect of this layer, and the sweep's highest-value
target.

Every count is parser-/instrument-derived with its command; the committed `tests/tooling/mutation_sweep.py`
runs it — a `0`-survivors read only against a full applied count, with per-mutant bytecode invalidation,
the `generated == enumerated` guard (F-12.9, which fired on its first use at #13), and the review-sweep
`worktree-HEAD == main` refusal (F-13.12). The single-killer table is instrument-emitted and locatable by
`path:line` + exact fragment (F-13.10).

---

## (1) Oracle power — sweep scope (Code executes; targets highest-value first, then oldest-first)

**1. The L6 through-line anchors — the structural claim the whole arc is built on.** Each is a *catalogue*
oracle (the engine's own output is the exact target), and each names a mutation that makes the shell compute
rather than select. All four consumers of the line get a mutation:

- **Exposure-as-a-parameter (R4.5, `shell/live_book.py`).** The §2 line's fourth consumer and the cleanest
  witness: **observing a fixing moves the MARK and leaves the exposure bit-for-bit unchanged.** Mutate so a
  fixing observation *recomputes* the exposure (the step re-derives exposures from its own market instead of
  carrying the supplied ones); the step-2-CVA-equals-step-1-CVA assertion must die. This is the mutation
  that proves the shell selects rather than computes — run it first.
- **Market-as-a-parameter (R4.1, `shell/lifecycle.py::advance`).** Mutate `advance` to re-anchor the curve
  from the book rather than take the passed `market`; must die against the market-is-an-input oracle.
- **Decision-as-an-input (R4.3, `shell/lifecycle.py::exercise` + `engine/hw_bermudan.py::exercise_decision`).**
  The shell is *told* the engine's `ExerciseDecision` and **refuses a false one by TYPE**. Mutate (a) the
  refusal so a fabricated decision is accepted — must die; (b) the `exercise_decision` extraction, which was
  bit-identical from the Bermudan — confirm it still dies to the Bermudan's own exercise oracle (the
  diverged-duplicate shape, F-11.1/F-12.2, now across an extraction).
- **Netting-set-as-an-input (R4.4, `risk/netting.py`).** Mutate the aggregation to take the *supplied* set
  rather than the trades the book then holds (Code's named R4.5 mutation, which died to 4); must die.

**2. The R4 XVA-on-position requirement + magnitude oracles (`risk/netting.py`).**
- **The netting benefit `CVA_netted ≤ Σ standalone EPEs`** — a requirement derived from the finance
  (survives a transcription error, §4). Mutate the aggregation to a sum-of-standalones (drop the netting);
  the requirement-with-a-strict-gap on the offsetting fixture must die.
- **The exact one-trade reduction** (netting-set CVA → single-trade CVA at a one-trade set) is exact by
  construction, so it needs its **companion exercising the two-trade offsetting set** (the §4 reduction-
  needs-a-companion rule) — confirm the companion is non-degenerate in the netting (trades with offsetting
  signs / different exposures).
- **The absolute-level protection-leg magnitude** (T43's scale-invariance trap): confirm the netting-set
  oracle set is not *all* scale-invariant — a uniform rescaling of a leg must be caught by an absolute-level
  oracle, not only the par-reprice / ordering / linearity.
- **The FVA two opposing channels (R4.4) and FVA-funds-the-clean-mark (R4.5).** Mutate the FVA base from
  the clean mark to the total (funding realized cash the book already holds); the `γ/(1+γ)·realized`
  overstatement pin must die, *and it must grow with every settlement* (not a one-step check — the error
  compounds, so a multi-settlement fixture is the non-degenerate one). Confirm the two-channel decomposition
  (mark-netting down, CVA-netting up) is asserted, not a direction (obligation-not-form, R4.4).

**3. Conservation and the lived sequence (R4.1/R4.5, `shell/lifecycle.py`).**
- **Conservation is a FIRST-ORDER LIMIT across the settle instant, not an exact identity across a time
  advance** (obligation-not-form, R4.1). Confirm the oracle is the per-step composition + the telescoping
  sequence-consistency, measured — *not* a pre-committed whole-life conservation value. Mutate to assert an
  exact cross-step identity; it must *not* be what the suite checks (a spec that pre-commits the form is the
  §4 anti-pattern).
- **"Shrinks as it lives" is NOT a law** (obligation-not-form's sixth win). The anchor is *every step
  materially below inception, per step* (4,662 → 432 → 432 → 2,051 measured — the exercise *raised* exposure
  by weakening the netting). Confirm no monotone-decrease assertion crept back; a fixture that makes
  monotonicity true by picking a stronger-offsetting entered trade is the bending the clause forbids.

**4. Proactive invariant-6 — now the STATEFUL version, the tenth-shape standing run extended to L6.** This
is the load-bearing run this arc, because L6 is the first layer where invariant 6 is exercised across a
**sequence** of advances, not one reprice:
- The **R4 opening-state standing premise (0596):** a lifecycle fixture must hold **non-zero opening
  remembered-state** (realized cash *and* observed fixings) before the event, so any step that must
  *preserve* prior state is exercised. R4.1 shipped a silent-value-loss defect (`advance` set
  `realized = settled`, discarding opening cash) invisible because every R4.1 fixture opened at zero cash —
  the F-1.2 systemic-fixture-convention family (the tenth degenerate shape) in L6's first tranche. Confirm
  the incremental-credit fix dies to a non-zero-opening-cash mutation, tree-wide across the shell.
- The **observe-once mechanism (R4.2):** mutate so a fixing is re-observed / overwritten on a later mark;
  the remember-a-fixing oracle must die. (This was an *agreeing-mechanisms* site — see item 6.)
- Confirm the **F-12.9 `generated == enumerated` guard covers L6's guards.** At #13 the guard fired on a
  bare-assignment site the generator's trailing-colon filter missed; the generator was extended. L6 adds
  stateful `is_historical` guards and comprehension guards (settlement, the netting premium schedules) —
  confirm the AST enumeration equals the generated set over the shell before any verdict is read. (F-12.9
  fired again at #13's remediation on exactly the comprehension-guard class; this is where it would bite.)

**5. The 12th degenerate-fixture shape — position standing in for identity (added 0605, R4.3/R4.4).**
Confirm the premise holds where it was written: (a) the fixture's collection puts the element-under-test
**not first** (R4.3, the option-first exercise), and (b) a guard keying off `exposures[0]` is exercised in
**both orders** (R4.4, the netting path-count yardstick). A mutation confusing position with identity must
die on both.

**6. The redundant-enforcement family — the new §4 clause's first re-audit (R4.5).** The clause graduated
at R4.5's deleted ordering guard (the fourth instance). Sweep for a *fifth*: anywhere one outcome is
produced or enforced in two places across L6 — the shell's event-ordering (single-homed to `advance`'s
backward-step refusal), the observe-once (R4.2, two mechanisms that agreed perfectly), the exercise
refusal. A mutation to one site surviving because the other covers it is the shape; the test-side enabler is
a loose `match=` (R4.5's `match="forwards|backwards|order"`). Confirm each refusal is pinned to **one**
site's exact phrasing.

**7. The oldest tree + the single-killer table — the standing regression, full-tree.** Re-audit #1's lesson:
the signature defect lives in the oldest instrument, not the arc just built. Run the instrument-emitted
single-killer table (F-1.2's drop-ψ at 2, the `mc_exposure.py:259` numéraire divisor single-by-design at 1
— pinned by path after the #12→#13 label-not-a-site correction, T25's promoted formula, the
previously-shipped-hole second killers F-4.1…F-4.5). A `0`-survivors read only against the full applied
count.

## (2) Consistency & duplication — scope (Code measures; candidates named)

- **Does L6 duplicate an L5 computation? — the through-line's duplication corollary.** The §2 line says the
  shell must not compute; a duplication *here* would be the shell recomputing a quantity L5 already produces
  (the exact §2 violation wearing a duplication's clothes). Measure whether `shell/live_book.py` and
  `shell/lifecycle.py` share a marking/exposure path that could drift from the L5 originals
  (`risk/mc_exposure.py`, `risk/credit_valuation_adjustment.py`, `risk/netting.py`), or whether they reuse
  them. The honest answer wanted: every number the shell shows is traceable to an L5/L4 call, none
  recomputed.
- **The netting-set aggregation vs the single-trade XVA (T25–T29).** The one-trade reduction is *exact*, so
  the netting path must **reuse** the single-trade exposure/CVA surface, not re-implement it. Measure for a
  parallel re-implementation (a second EPE walk) that could diverge.
- **The `exercise_decision` extraction (R4.3).** Bit-identical from the Bermudan at build — confirm no
  divergence crept in (the drifted-duplicate shape), and that the Bermudan still reads the same surface it
  exposes.
- **No rule-of-two newly overdue.** R4 reused the whole XVA/exposure surface and R1's `Position`/
  `MtMReport`; name any abstraction now at its second consumer (candidate, not a finding until measured).

---

## (3) Register accuracy — DONE (Cowork)

- **`docs/arcs/R4_lifecycle_xva.md`:** all of R4.1–R4.5 marked DONE, R4 closed at 5 of 5, the "After R4"
  note pointing at re-audit #14 as the track switch and R5 as the statistical-oracle tier. **Current.**
- **`docs/to_go_deeper.md`:** R4.3's routes 2/3 (the holdable HW Bermudan / the vocabulary bridge) recorded;
  the **0596 redundant-enforcement watch is graduated and struck** (it became the §4 clause at R4.5 — confirm
  the watch line is removed, not left as a live watch alongside the clause). The arc's deferred items from
  the arc plan — a full event-driven lifecycle engine (corporate actions / novations / compression) and
  collateral/margin dynamics over time (VM/IM calls as lifecycle events) — recorded as `to_go_deeper`, pulled
  when a product needs them (§6). **Current.**
- **`OPEN.md`:** OI-11 (the slow-gate Windows-bunching watch, ruled non-quantitative build-plumbing — stays
  in the ledger, not a §9 gate) and OI-12 (`test_vix_quadrature.py` slow-test-exempt) present; suppressions −
  ledger entries = 0. **Current.**
- **`references.md`:** **no new source this arc** — R4 is a structural arc, oracle = the verified catalogue,
  reusing the XVA/exposure surface (`CREPEY-2026`, `CAPINSKI-ZASTAWNIAK` already `worked-from`). No stale
  `in-hand`→`worked-from` drift. `PAGES-2018` and `KROESE-TAIMRE-2011` correctly **still `in-hand`** — they
  flip at the first R5 tranche that cites them, which has not been built. **Current.**
- **`docs/STATUS.md`:** the generated inventory carries **Shell (L6, stateful): 2** and the R4 roster at 5
  of 5 (detected by presence — the capstone forecast row flipped on detection, so the column cannot read
  done early). **Owed (the §9 (4) hand-refresh):** the curated 1.0 scorecard — R4 ("risk a position over
  its life") is now built; the remaining open column is **R5 (time-series / VaR)**, the last structural one.
  The scorecard refresh is folded into the remediation tranche with the other (4) artifacts.

## (4) Charter staleness + the track switch — DONE (Cowork)

**Staleness: clean.** Two charter advances landed *during* R4, both at their **fourth instance** (the
consolidation rule working, not a judgement call):
- **§2 — the L6 through-line.** "The shell's inputs are the engine's outputs; L5 computes, L6 selects,"
  with the four consumers (market R4.1, exercise decision R4.3, netting set R4.4, exposure R4.5) and the
  *observing-a-fixing-moves-the-mark-not-the-exposure* witness. Describes reality; promoted from the arc
  plan at the fourth consumer. **No tension.**
- **§4 — the redundant-enforcement clause.** The refusal-oracle bullet generalised into the family (four
  sub-shapes: masked-by-convenience fixes, diverged copies, agreeing mechanisms, an agreeing guard + a loose
  `match=`), remedy §6 single-home; the 0596 `to_go_deeper` watch graduated and struck. **No tension.**
- The **12th degenerate-fixture shape** (position/identity, 0605) sits in the §4 family list. Current.
- R4 otherwise **grew the charter not at all** beyond these two — obligation-not-form took three more
  confirming instances this arc (R4.1 conservation-limit, R4.4 FVA two-channel, R4.5 "shrinks is not a law")
  and added no clause. The converged-arc pattern holds: a book- or catalogue-grounded arc's lessons are
  ruled instances of existing clauses, so the charter covers new cases rather than growing.

**(4) TRACK SWITCH → structural R5 (time-series / VaR), the LAST structural column.** The §1 default is a
swing to literature (R4 was structural), but the swing is *overridable when the coverage map says one side
is starving*, and it does: the 1.0 purpose is "represent, value, and **risk** a position — price + greeks +
calibration + scenario/P&L," and the one risk dimension the catalogue still cannot express is a
**distribution over many repricings** — historical/simulated VaR, validated by backtesting. Every other
structural column (R1 representation, R2 greeks, R3 scenario/P&L, R4 lifecycle) is built; R5 is what remains
between here and 1.0. So the coverage map overrides the literature swing and the track **repeats
structural → R5**. *(Bernardo owns §1 and may redirect to a literature arc instead; this is the re-audit's
read, not a final ruling. The arc plan's "After R4" note already anticipated this.)*

**And opening R5 is itself a §4 ruling.** R5 is the **statistical-oracle tier** — the deliberate §4
extension that §1 and `out_of_method.md` have held open since the XVA spine arc. VaR's number is not a
closed form; it is a quantile of a simulated P&L distribution, validated by convergence and backtesting —
exactly the "no closed form, cross-check, or requirement-identity" the oracle gate currently refuses. So the
R5 arc plan cannot be written without first ruling *what a statistical oracle is allowed to be* under §4.
That ruling and the R5 arc plan are the boundary artifacts, written separately (see `docs/arcs/` and the §4
edit), and are the second half of this re-audit's (4) pass.

---

## Remediation

Per the standing pattern (#5/#6/#7 precedent), the sweep's findings are ruled by Cowork and become **one
test/tooling remediation tranche** (plus the §9 (4) STATUS scorecard refresh and any charter edit the sweep
surfaces), after which the **R5 arc boundary opens**. Re-audit #14 is logged complete when that tranche
lands. Code's (1)/(2) measurements append below.
