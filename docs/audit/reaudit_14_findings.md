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

---

# PASS (1) AND (2) — RESULTS (Code, 2026-12-27)

Run from a `git worktree` at `main` (`b6c632b`), the committed `tests/tooling/mutation_sweep.py` with
every guard armed. Every count is instrument-emitted.

**Headline: 0 shipped mispricings, 4 findings, 3 of them real oracle holes** — the first re-audit since
#10 to find holes rather than confirm their absence, and two of the three are in the *newest* layer
while the third is in the audit's own instrument.

## (1) Oracle power

### 1. The L6 through-line — **applied 5/5, killed 5, survived 0, zero single-killers**

The structural claim the arc rests on, and the one no prior re-audit could probe. Each mutation makes
the shell **compute** what it should have been handed.

| mutation | site | killers |
|---|---|---|
| the shell picks its own netting set, not the trades then held | `shell/live_book.py:134` | 4 |
| `advance` ignores the passed market and keeps its own prints | `shell/lifecycle.py:183` | 8 |
| the shell accepts a decision the induction would not have made | `shell/lifecycle.py:300` | 2 |
| the netting set is the supplied set, not the trades then held | `shell/live_book.py:199` | 4 |
| each step advances from inception, so the life never accumulates | `shell/live_book.py:178` | 2 |

**The through-line holds under mutation.**

### 2. XVA-on-position requirement + magnitude — **applied 4/4, killed 4, survived 0**

| mutation | killers |
|---|---|
| **T43 scale-invariance:** the netted leg uniformly rescaled ×2 | 5 |
| the positive part taken per trade (the netting benefit destroyed) | 8 |
| the FVA funded on the mark less **inception** cash | 2 |
| the FVA funded on the **total** mark | 2 |

**T43's trap is shut:** a uniform ×2 rescaling dies to 5, so the netting oracle set is not wholly
scale-invariant — the absolute-level pin (netted EPE against an independent per-path computation at
`rel=1e-12`) does the work a par-reprice/ordering/linearity set could not. A **fifth** mutation in this
area survived and is **F-14.2** below.

### 3. Conservation and "shrinks is not a law" — **confirmed, by reading**

No monotone-decrease assertion crept back: the only occurrence of "monotone" in
`tests/L6/test_live_book.py` is the docstring explaining why none exists. The committed anchor is
per-step materiality against inception, and no exact cross-step conservation identity is asserted.

### 4. Proactive invariant-6, now STATEFUL — **applied 48/48, killed 48, survived 0**

`generated == enumerated` **asserted at 48 before any verdict was read** (F-12.9's guard; 47 at #13,
plus the shell's new site). The mutation is a faithful inversion — `is_historical(` → `not
is_historical(` — valid in every syntactic position the predicate takes, so the generator needs none of
the per-shape filters that mis-enumerated at #12 and #13.

The stateful halves, swept separately: **the 0596 opening-state premise holds** (R4.1's shipped defect
re-introduced — `realized = settled`, discarding opening cash — dies to **7**), and **observe-once
holds** (a later projection overwriting a remembered print dies to **4**).

### 5. The 12th degenerate shape — position standing in for identity — **holds**

The netting grid yardstick re-pointed from `exposures[0]` to `exposures[-1]` dies to **4**. The premise
is exercised where it was written.

### 6. The redundant-enforcement family's first sweep — **a FIFTH instance found: F-14.4**

### 7. The oldest tree + the single-killer table — **4 of 5 killed, 1 survived (F-14.5)**

Re-audit #1's lesson applied to itself: the signature defect lives in the oldest instrument. The
standing F-1.2 targets, **re-enumerated rather than inherited** — and the re-enumeration is the finding,
because there are **four** `ψ` sites where three re-audits recorded three.

| site | mutation | verdict |
|---|---|---|
| `engine/yoy.py:114` | the first period's accrual dropped | killed (3) |
| `engine/yoy.py:126` | `yoy_inflation_leg_value`'s accrual dropped | killed (3) |
| `engine/yoy.py:136` | `yoy_fixed_leg_value`'s accrual dropped | killed (2) |
| `engine/yoy.py:152` | **`yoy_par_rate`'s annuity accrual dropped** | **SURVIVED → F-14.5** |
| `risk/mc_exposure.py:259` | the T26 Leg B numéraire divisor inverted | killed (1) |

The single-killer table, instrument-emitted and locatable by `path:line` + fragment (F-13.10's
remediation working — the #12 "16" was a label, not a site):

| site | fragment | killers | note |
|---|---|---|---|
| `src/pricebook/risk/mc_exposure.py:259` | `value / bond_end` | 1 | single-by-design, as #2/#3/#4/#6 recorded |

---

# FINDINGS

## F-14.1 — the F-13.12 guard checks the branch NAME, so it passes the stale tree it exists to refuse. **HOLE (the audit's own instrument)**

`mutation_sweep._refuse_unless_at_main` asserts `git rev-parse --abbrev-ref HEAD == "main"`. The
invariant it enforces is *the tree is at current main* — a statement about a **commit**. Checking the
name fails in both directions, and the dangerous one is **demonstrated, not argued**:

```
branch name: main
HEAD       : ce82ac2  (5 commits stale)
real main  : b6c632b
→ GUARD PASSED a tree 5 commits STALE
```

That is F-13.12's exact failure mode — a stale review tree reporting on a commit it is not at — walking
through the guard written to prevent it. §4's "an oracle must contain the failure in its domain",
committed against the audit's own instrument for the **third consecutive re-audit**.

The mirror edge cost this run real time: a **detached** worktree at main's exact SHA — the only shape
available when the build tree already has `main` checked out, since git refuses one branch in two
worktrees — is **refused**, so the guard pushes the reviewer off the correct setup toward the looser one.

**Proposed remediation:** compare commits, not names — `rev-parse HEAD` against `rev-parse main`, both
reported in the refusal per the refusal-oracle clause. That accepts a detached tree at main and refuses
a branch named `main` that has drifted, which is the invariant as stated.

## F-14.2 — the R4.5 fixture settles ONCE, so "the FVA overstatement grows with every settlement" is prose, not an oracle. **HOLE (oracle domain)**

Cowork's scope named this exactly ("not a one-step check — the error compounds, so a multi-settlement
fixture is the non-degenerate one"). Measured:

```
realized cash at each REPORTED step:
  2026-07-14   730,000.00
  2026-10-12   730,000.00
  2027-01-15   730,000.00
```

The single settling cashflow pays **before** the first reported step, so `current.realized` takes **one
value** across the whole life. So the compounding claim — made in the module docstring and the CHANGELOG
— is exercised by nothing, and the base is blind to any constant equal to that level: a hard-coded
`Money(730_000.0, …)` in place of `current.realized` **survived the whole L6 suite**
(`applied 1/1, killed 0, survived 1`).

This is the F-7.1 family (a literal the chosen fixture happens to make correct) at a **lifecycle**
quantity rather than a day-count one. Candidate **thirteenth degenerate-fixture shape**: *a remembered
accumulator that takes a single value across every step that reads it* — distinct from the tenth
(a schedule that never straddles), because here the event *does* fire; it simply fires once, and before
the window the oracle looks through.

**Proposed remediation:** a second settling cashflow dated between two reported steps, so realized cash
takes ≥2 distinct values and the growth is measured rather than claimed.

## F-14.3 — two C10-family pay-boundary sites do NOT compose the `is_historical` atom, and the standing sweep cannot see them. **(a) HOLE, (b) no action**

The standing proactive run enumerates **call sites of the atom**, so a site that writes the comparison
out is invisible to it: "48/48 tree-wide" is complete over *callers*, not over *the boundary*. This is
C10's own T41b addendum recurring — *"'guarded — structurally' means divergence between callers is
impossible, never that every site is a caller; counting the callers is part of re-deriving the row"* —
and counting them is this re-audit's job. An AST sweep for date-boundary comparisons found two in the
C10 family:

- **(a) `shell/lifecycle.py:221` — `month <= to`, R4.2's observe-once filter (NEW this arc).** A print
  on or before the book's new date is a *fact*: invariant 6's boundary applied to a fixing instead of a
  flow. Flipping it to `month < to` **SURVIVED** the suite — so the boundary is not merely outside the
  enumeration, it is **unoracled**. No fixture carries a print dated *exactly at* a step's date (every
  print is strictly earlier), so `<` and `<=` are indistinguishable. The atom's own boundary test
  (`tests/L0/test_valuation_boundary.py`) would have covered this site had it composed the atom.
- **(b) `risk/collateralised_capstone.py:137` — `pay <= observed`** in the exposure walk (older tree).
  Also a non-caller, but flipping it dies to **17**. Non-caller status is therefore not itself the
  defect; the untested boundary at (a) is.

**Proposed remediation for (a):** compose the atom (`is_historical(month, to)`) *and* add the boundary
fixture — a print dated exactly at the step. Composing alone would move it inside the enumeration;
the fixture is what makes the boundary oracled.

## F-14.4 — `max(swap_value(...), 0.0)` is written TWICE, and dropping the floor from the decision copy survives. **HOLE — the FIFTH redundant-enforcement instance**

`engine/hw_bermudan.py:293` (`exercise_decision`, what the shell reads) and `:322` (inside
`price_hw_bermudan`'s own exercise helper, what the price is built from) hold the same expression. Both
currently agree, which is sub-shape **(c)** of the new §4 clause — *agreeing mechanisms*. Dropping the
floor from the decision copy **survived** `tests/L6/`, `tests/L5/` and `tests/L4/test_hw_bermudan.py`,
because every price oracle exercises the induction's copy and the shell's decision tests do not
discriminate on the floor.

Measured consequence:

```
   state     swap_value      floored   decision.exercise
   -0.03      -0.082031     0.000000               False
   -0.01      -0.024941     0.000000               False
     0.0       0.002448     0.002448               False
    0.02       0.055018     0.055018                True
```

Unfloored, `exercise_value` is reported **negative** where the floor gives `0.0` — wrong, since the
holder has a right and not an obligation. **No shipped mispricing:** the `exercise` verdict is unchanged
(the continuation value is non-negative, so both forms say hold) and the shell refuses a false decision,
so no wrong transition can occur. What is wrong is a **public field of `ExerciseDecision`** in states
nothing currently reads — and it is not an equivalent mutant: §4 requires equivalence be *proved*
bit-identical, and these outputs differ.

**Proposed remediation:** §6 single-home — one `exercise_value` expression serving both the induction
and the decision, so the floor cannot be dropped from one copy; plus a decision oracle in a
negative-swap-value state, which no fixture currently supplies.

## (2) Consistency & duplication — RESULTS

- **Does L6 duplicate an L5 computation? No — measured.** `shell/live_book.py` contains exactly **one**
  arithmetic operation of its own, `clean = mark.pv - current.realized`, and that is arithmetic on
  remembered state (the §2 line's own vocabulary), not a re-derivation. Every other number it reports
  comes from a call: `advance`, `exercise`, `total_mark`, `netted_exposure`, `mc_exposure_cva`,
  `funding_valuation_adjustment`. The honest answer the scope asked for holds.
- **The netting aggregation reuses the single-trade surface rather than re-implementing it.**
  `risk/netting.py` holds `np.sum` and **no** `maximum`, `mean`, trapezoid or `.estimate()` — the
  positive part and the EPE walk stay with `SimulatedExposure.estimate()` / `mc_exposure_cva`, so the
  exact one-trade reduction is exact by construction, not by coincidence.
- **No `exercise_decision` extraction drift — there is nothing to drift.** It *calls*
  `price_hw_bermudan` with the `continuation_at` recorder, so one induction serves both price and
  decision. (The duplication that *does* exist there is the exercise-value floor — F-14.4.)
- **`_due_between` single-homes the invariant-6 predicate through `_due`**, so "settled" means one thing
  at both ends of the window — the §4 clause's remedy already applied where the arc could most easily
  have written two guards.
- **No rule-of-two newly overdue.** R4 reused the XVA/exposure surface and R1's `Position`; nothing sits
  at an unserved second consumer.

## F-14.5 — a FOURTH `ψ` site, unswept by three prior re-audits, and F-1.2's ORIGINAL cause is still live at it. **HOLE (oracle domain)**

Re-audits #1, #4 and #13 swept F-1.2's linker-accrual `ψ` and recorded **three** sites. There are
**four**: `engine/yoy.py:152`, the annuity inside `yoy_par_rate`. Dropping `ψ` there **survived** the
full suite, and the reason is the one F-1.2 was named for:

```
accruals (psi) in the par-rate fixture: [1.0, 1.0, 1.0, 1.0, 1.0]
annuity weighted   = 4.5737696655
annuity UNweighted = 4.5737696655   (ratio 1.000000)
true par rate      = 0.00038514
par with psi dropped = 0.00038514   (+0.000%)
```

**τ = 1 exactly.** The non-unit-`ψ` fixture that kills the two leg sites (`yoy_inflation_leg_value` at
3 killers, `yoy_fixed_leg_value` at 2) **does not reach `yoy_par_rate`**, whose own schedule is annual
ACT/365F — so `ψ` and `1.0` are the same number and the site is invisible for precisely the reason
re-audit #1 recorded as the project's signature defect.

And the surrounding oracles cannot help, by their own design:
- the par-reprice is **explicitly telescoping** — its docstring says so (*"a consistency guard,
  telescoping by nature, kept for that reason only"*);
- the straddling-vs-truncated identity compares **two par rates computed the same way**, so it
  telescopes with respect to `ψ` as well;
- the only absolute check is the band `0.0 < par < 0.10`, which a few-percent error sits inside — and
  at τ = 1 the error is not a few percent but **zero**.

**No shipped mispricing:** the code is correct and the priced legs carry `ψ` and are oracled. What is
missing is any oracle that would notice if it stopped.

**Proposed remediation:** extend the existing non-unit-`ψ` fixture to `yoy_par_rate` — a semi-annual (or
ACT/360) schedule so `ψ ≠ 1` — and pin the par rate against an independently weighted annuity, which
does not telescope. One fixture closes the fourth site and the τ=1 premise at once.

**Process note, worth as much as the finding:** the first attempt at this sweep used the fragment `psi`,
which also matches inside `first_psi` — producing `first_1.0`, a syntax error. The instrument reported
**ERRORED, not killed** (pytest exit 2), which is exactly the clause T52 built it for: by return code
alone that run is indistinguishable from a test failure, and a false *kill* hides a hole the way a false
green does. The site was re-addressed with a precise fragment rather than counted.
