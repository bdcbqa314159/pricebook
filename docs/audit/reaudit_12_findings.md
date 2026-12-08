# Re-audit #12 — the R3 scenario/P&L arc close (the THIRD structural-arc re-audit)

**Trigger:** arc close — R3 (scenario / P&L) closes with T102. **Tranches since #11** (at T93,
remediated T94): T94–T102, nine — the R3 structural arc proper is T94 (the #11 remediation) · T99 (R3.1
scenario primitive) · T100 (R3.2 the explain) · T102 (R3.3 the mixed-book capstone), with the
presentation/CI window (T95 README · T96 parallel `tests` · T97 job-split · T98 publication boundary ·
T101 the carried items + the three_halves engine cliff) interleaved. The 11-tranche cadence counter is
at nine, so **arc-close is the trigger**, not the counter.

**Tree:** `main` after #123 merges (v0.104.0, floor 3664). The sweep (passes 1–2) runs **post-merge**,
on `main`, from the `analysis/` read-only copy, independent of the builder (§9). **Scope set by Cowork
here;** passes (1) oracle power and (2) consistency/duplication are **Code's execution**, (3) register
accuracy and (4) charter staleness + the track switch are **Cowork's** and are written below.

Every count the sweep reports is **parser-/instrument-derived** and carries the command that produced
it (F-9.2); the committed instrument is `tests/tooling/mutation_sweep.py` (§9), and a "survivors: 0" is
read only against a **full applied count** with **zero errored** and **per-mutant bytecode
invalidation** (re-audit #4 / T46 clauses).

---

## (1) Oracle power — sweep scope (Code executes; targets set here, highest-value first)

The R3 arc is **architecture-first** (§1 structural): its oracles anchor against the **verified
catalogue**, not a book, so the sweep probes whether the composition identities, the convergence
**rates**, and the refusal splits actually have teeth — not whether a number matches a source.

1. **The R3.1 scenario primitive — the teeth are NOT the exact-reprice identity (it telescopes).**
   `risk/scenario.py`. Mutate: (a) **shocked-snapshot isolation** — a mutation that lets a shock mutate
   the base snapshot must die (the R2.1 immutability oracle, one layer up); (b) **composition
   order-independence** and the **joint ≠ sum interaction** — a *linearising* engine that drops the
   interaction term must fail the joint-vs-composed check (the structural oracle with teeth, per the arc
   doc); (c) the **`CurveNotBumpable` single-homed conversion** (`refusal_as_value`) — a mutation
   routing a non-bumpable curve back through `where_applicable` (re-creating F-11.6's silent zero) must
   die. CurveNotBumpable is a *new T99 sibling* — sweep its construction and the single-homing.

2. **The R3.1 `applied_to` per-model/per-book split — JUST CORRECTED at T102, confirm it is not a
   single-killer.** Reverting the per-model tolerance to a blanket refusal dies to **9 tests** (Code's
   count); confirm, and confirm the per-model and per-book arms each have an independent killer. **Named
   single-killer target:** the **per-book refusal** (nothing-in-the-book-accepts) is, by Code's finding 4,
   **inherently single-killered today** — the only other route to "nothing accepted" is the absent-asset
   `KeyError`, which never reaches it. Record it; its **hardening path is the typed-refusal tranche**
   (to_go_deeper, finding 4), not a second fixture now. §9's second-killer preference applies once that
   route is typed.

3. **The R3.2 explain — the correctness anchor is the residual CONVERGENCE RATE (T25), and a wrong
   greek must break it.** `risk/attribution.py`. The decomposition identity telescopes (guard only);
   the teeth are: (a) a mutation **dropping/mis-scaling gamma** leaves the residual at the first-order
   rate where second-order was claimed; dropping delta corrupts the first-order rate — both must fail
   (the R2↔R3 cross-check, oracle 3); (b) **each term's VALUE pointwise** (T43 magnitude) — a
   present-and-signed but mis-scaled term (dropped chain-rule factor) must die; (c) the **T100
   expansion-order regime** — confirm the second-order rate test sits at `shock ≫ FD-step` and the
   companion asserts the rate degrades below the step (a rate tested below the step reads "verified" off
   FD noise — the F-5.3 satisfied-clause trap, now a §4 clause). `Axis` bundles factor+shock+step; a
   mutation deriving the step from the shock (a chord-delta) must collapse the residual and die.

4. **The R3.3 capstone — additivity on the inert-trade fixture, and the mixed-book rate with cross
   terms live.** The inert commodity trade (zero to two axes, real to the third) is the sharpest
   additivity oracle (finding 5): a mutation dropping or double-counting a trade must die. The
   mixed-book residual's second-order rate with the **spot×vol (vanna)** cross term live is the
   book-level R2→R3 closure — confirm it is not degenerate (the convexity non-trivial, the shock in the
   measured regime). **Note the scenario-unreachable R2.5 commodity cross-gamma** (finding 3) — it is
   not a sweep target (unreachable by construction), it is a to_go_deeper gap.

5. **The IP-critical non-arc oracles (T98) — sweep HARD, highest stakes in the window.** The
   publication boundary is **default-deny** and guards against republishing copyrighted mathematics.
   Confirm each can fail: (a) the **allow-list** assertion (`docs_dir == site_src/`, `!= "docs"`, no
   internal dir leaking) — a mutation pointing it at `docs/` must fail the deploy-workflow fail-closed
   check, not only the suite; (b) the **generated-page no-source-content assertion** (the bibliography
   carries no mathematical notation — 19 kinds) — a mutation letting notation through must die; (c) the
   §7 **`verify.py locators`** gate (no document filename/path in tracked files) — its seeded-leak test
   at a tracked path must still trip. These three are the window's highest-value targets: a false green
   here is a copyright leak, not a mispriced trade.

6. **The CI-measurement surface (T95–T97) — confirm the gates that enforce the gates.** The **status
   drift gate** (T95/`status.py`): a stale `STATUS.md` must fail the suite (the generated block, not
   the curated one). The **`verify.py gates`** agreement (charter list ↔ `ci.yml`): the new PR/`main`
   tier and the `verify` aggregator job must be what `main` protection requires (§9's enforcement-layer
   can't-fail clause — Bernardo's own finding). The **floor discovery** is total (every test dir
   enumerated, incl. `tests/tooling/`).

7. **The standing regression — proactive invariant-6, the oldest tree, the single-killer table.**
   Proactive invariant-6 across **every** module with a historical-flow filter (the tenth-shape rule) —
   R3's scenario/attribution all carry the settled-trade→zero premise (T100 oracle 5, T102 oracle 4);
   confirm the settled-ITM fixture reaches the branch and a dropped filter dies. The oldest-tree
   canonical targets (F-1.2 drop-ψ, the numéraire divisor, T25's promoted formula) and the
   previously-shipped-hole second-killer table must all still hold. **The R-track standing premise**
   (F-11.3, the settled-branch premise that graduated at #11): confirm R3 honoured it — this is the
   third consecutive R-track tranche set, so the premise's graduation is under test.

---

## (2) Cross-tranche consistency & duplication — scope (Code measures; candidates named here)

- **The per-model-tolerate / per-book-refuse pattern — a rule-of-two candidate.** `book_greek` (R2.4)
  and now `Scenario.applied_to` (T102) both draw the same split: tolerate a factor a *model* cannot
  take, refuse only when *no trade in the book* accepts it. Two present consumers sharing a **shape** —
  measure whether the refusal/tolerance logic is duplicated and should be single-homed (§6 rule-of-two),
  or whether they share only a word. If duplicated, the extraction gives the per-book refusal its
  structural guard (bears on target 2's single-killer).
- **The scenario `Bump`s vs the `book_greeks` bumps** (`risk/bumps.py` shared import) — confirm no
  divergent re-implementation (the F-11.1/F-11.2 shape: a duplicated guard that drifted).
- **The three CI-measurement clauses** (§9 parallel / paired-controlled / job-split) — consistency:
  are the threshold-vs-effect-size rule and the isolation rule stated once and referenced, or restated
  divergently across the T96/T97 CHANGELOG and the charter?
- **The `Axis`/factor-list bundling** (attribution) vs `book_greek`'s factor tuple — shared shape?

---

## (1)+(2) FINDINGS — Code's execution (sweep batches A/B + the duplication pass)

**Setup, and a flaw in it caught before it could invalidate anything.** The sweep runs from a
gitignored `analysis/` worktree at `main`'s `d23f9ab` (§9 independence). My first attempt used
`git archive`, which was broken two ways and *looked* fine: no `.git`, so `git ls-files` returned
nothing and every tracked-file gate collapsed (3594 tests collected instead of 3664, one locators test
failing); and the editable install still pointed at the **parent** `src`, so mutations in the copy
might never have executed — a false clean sheet of exactly T46's shape, one level up. Rebuilt as a
worktree, and the T46 discipline applied to the harness itself: halving a delta term *in the copy* was
confirmed to fail the copy's tests before any verdict was trusted. Baseline 3664 green.

### Batch A — target 5 (the IP boundary) and target 1 (R3.1): **7 applied / 7 killed / 0 survived**

| mutation | killers |
|---|---|
| IP-5a: `docs_dir` → `docs/` (publishes every internal spec and audit finding) | 2 |
| IP-5b: `show_docstring_description: true` (republishes transcribed formulas) | **1** |
| IP-5c: the bibliography generator stops halting at the bullets (the register's equation tables leak) | 2 |
| IP-5d: `locators` stops scanning `.md` (a document filename in a doc file slips) | 3 |
| R3.1-a: the shock is never applied | 15 |
| R3.1-b: each shock applied to the base (a *linearising* engine) | 4 |
| R3.1-c: the single-homed conversion stops converting (F-11.6's silent zero returns) | 7 |

**The publication boundary holds under every attack.** R3.1's teeth are real and thick — the
telescoping identity is not what catches these.

### F-12.3 · the window's highest-stakes guard is a SINGLE-KILLER
`IP-5b` dies to **one** test. A later test deletion silently re-opens a **copyright leak**, not a
mispriced trade. §9 prefers a second killer for a previously-shipped hole; this is stronger — the
consequence is legal, not numerical. *(A second, non-suite layer does exist: T98's fail-closed deploy
check inspects the rendered bytes. The sweep counts suite tests, so `1` is accurate about the suite.)*

### F-12.4 · and that guard's DOMAIN is incomplete — the satisfied-clause trap, on IP
The installed handler offers **15** `show_docstring_*` switches. `mkdocs.yml` pins **9**. The test
collects `{k: v for k, v in options.items() if k.startswith("show_docstring")}` — i.e. only what the
config *already contains* — so it asserts "every docstring switch is off" while six sit at their
defaults: `classes`, `functions`, `modules`, `receives`, `type_aliases`, `type_parameters`. A handler
upgrade adding a switch would be unexamined by construction.

**Severity: latent, not live** — the deployed `/api/` page was fetched and carries **no** mathematical
notation. **Remedy (closes F-12.3 and F-12.4 together):** derive the required set from the installed
handler and assert every one is pinned false. That is both the missing second killer and the closed
domain, and it fails when the handler grows rather than when someone remembers to look.

### (2) Duplication — four candidates measured, three findings

### F-12.1 · `Scenario.applied_to` re-implements `where_applicable`'s tolerance
Proven equivalent, not argued: `inline == where_applicable(bump)(...)` on absent-only, present-only,
absent-then-present and present-then-absent. **Only half the pattern is shared** — `book_greek` has no
per-book refusal because a book with no exposure has a *zero greek*, which is correct, while a stress
nothing responds to must refuse. So single-home the tolerance; do **not** merge the refusals (§6 in
both directions, as ratified at T100 for the second differences). Single-homing also hands the
per-model arm `where_applicable`'s existing killers — which is the bearing on target 2 Cowork predicted.

### F-12.2 · `_shifted` is duplicated BYTE-FOR-BYTE
`book_risk.py:146` and `attribution.py:191`: identical signature, identical three-line body (AST-
compared). The F-11.1/F-11.2 shape — a duplicated helper that drifts when one copy is fixed. Mine,
from T100, written in the same tranche whose docstring explains why the two `_second_difference`s must
*not* merge; I checked the function I was thinking about and not the one I had copied.

### F-12.5 · the bump↔step pairing is BY HAND, and has already mis-paired once
`book_risk` carries five parallel step constants (`_SPOT_BUMP`, `_GAMMA_BUMP`, `_VOL_BUMP`,
`_CURVE_BUMP`, `_THETA_DAYS`) paired with a bump at each call site, so nothing makes a mis-pairing
visible — and **`_second_difference` hardcodes `_SPOT_BUMP` as its inner step for any bump it is
given.** Correct today only because gamma is its sole consumer and the spot step suits it; a vol or
curve second difference routed through it would differentiate a volatility on a *price*-sized step.
`Axis` (R3.2) bundles exactly that pair, which is why the attribution's own second difference cannot
make this mistake. The remedy is the partial shape — a factor with its differentiation scale — not
`Axis` itself, since `book_risk` has no use for a `shock` and §6 forbids a carried-but-unread field.

### Batch B — targets 3 (the explain) and 4 (the capstone): **5 valid / 5 killed**, 1 invalid

| mutation | killers |
|---|---|
| R3.2-a: the second-order term loses its HALF | 5 |
| R3.2-b: delta mis-scaled 1% (a dropped chain-rule factor) | 7 |
| R3.2-c: the CROSS term dropped (the mixed partial the identity cannot see) | 3 |
| **R3.2-d: the FD step DERIVED from the shock — the chord-delta** | **5** |
| R3.3-b: an empty stress set returns an empty report | 1 *(inherent — there is one empty set)* |

**R3.2-d is the one that mattered.** Deriving the step from the shock turns delta into a chord across
the move, which explains a symmetric move almost exactly and collapses the residual — it was the
design mistake actively tempting while `Axis` was being built. Had it survived, T100's convergence-rate
oracle *and* the §4 expansion-order clause resting on it would have been anchored to nothing.

### Batch B2 — the corrected mutation plus invariant-6: **3 applied / 2 killed / 1 survived**

| mutation | killers |
|---|---|
| R3.3-a': every row computed from the FIRST scenario's axes | 2 |
| inv6-a: the explain drops all but the first axis from the realised reval | 4 |
| **inv6-b: `scenario_pnl` stops propagating the BASE's refusal** | **SURVIVED** |

### F-12.6 · the per-book refusal fires VACUOUSLY on an empty assignment (mine, T102)
`all(shocked is original for ...)` over **zero** models is vacuously true, so a book with an empty
`assignment` refuses with *"no model in this book carries any factor this scenario shocks"* — which
**pre-empts the correct diagnosis**, `value()`'s *"the pricing configuration assigns no model to
EuropeanEquityOption"*. And it **raises** where `scenario_value`'s signature promises a returned
`PricingFailure`: the exact contract violation R3.1 was built to fix, reintroduced by the T102 guard
that was supposed to protect the same contract. Remedy: refuse only when there *were* models and none
accepted — one added condition. The classic vacuous-`all()` trap, and the premise to assert is that the
book has models at all.

### F-12.7 · the B2 survivor is NOT an equivalent mutant — it is a real, uncovered hole
Adjudicated by measurement rather than by argument (§4 demands equivalence be *proved*). Removing
`scenario_pnl`'s base-refusal early return is **observable**: for a book whose model carries a market
without the equity, the **base** path *returns* a `PricingFailure` ("no equity data") while the
**shocked** path *raises* `KeyError` ("cannot bump ACME") — T102 finding 4's absent-asset route. So the
early return is what currently keeps `scenario_pnl` honouring its `| PricingFailure` type for that
book, and **no test covers it**, which is why the mutation survived. Remedy: a test asserting that a
book whose base fails yields a *returned* failure from `scenario_pnl`, not a raise. It also shows the
early return is accidentally **shielding callers from finding 4's `KeyError`** — so the typed-sibling
tranche (finding 4) and this are related, and fixing finding 4 is what makes the shield unnecessary
rather than load-bearing.

### Batch C — target 2 (the tolerance arms) and target 7 (the OLDEST tree): **6 applied / 6 killed / 0 survived**

| mutation | killers |
|---|---|
| T2-a: the per-MODEL tolerance arm removed (R3.1's blanket refusal restored) | 10 |
| T2-b: `where_applicable`'s tolerance removed (R2.4's arm) | 18 |
| T7-a: F-1.2's dropped `ψ`, first period | 3 |
| T7-b: F-1.2's dropped `ψ`, the YoY leg accrual | 3 |
| T7-c: F-1.2's sibling — the FIXED leg's `ψ` (survived all 2323 tests at re-audit #6) | 2 |
| T7-d: re-audit #2's numéraire divisor (recorded **single**-killer, Leg B only) | **16** |

**Target 7 — the signature defect is NOT recurring, measured rather than hoped.** §9 requires the
sweep reach the oldest tranches, because re-audit #1's only hole lived in the oldest instrument and
surfaced only when the sweep was extended past the recent arc. All three F-1.2 `ψ` sites still die,
including the fixed-leg sibling that needed a non-unit-`ψ` fixture to become visible at all. And the
numéraire divisor, **recorded as a single-killer at re-audit #2**, now reads **16** — later arcs
*thickened* it rather than eroding it. An oracle strong when written is still strong twenty tranches on.

**Target 2 — both arms have independent killers, so F-12.1 is pure cleanup.** Per-model **10**,
`where_applicable` **18**. Cowork flagged this as possibly bearing on the per-book single-killer; it
does not — single-homing would *hand* the scenario arm the book arm's 18 killers, but neither arm is
thin today. Worth stating plainly so the remedy is not mis-prioritised as urgent.

### (7) The PROACTIVE invariant-6 run — **36 of 36 guards, zero survivors** (two passes)

The tenth degenerate-fixture shape is swept by standing order, not by per-tranche premise assertion,
because it bit **three times**: T40 shipped a 73% annuity overstatement, T42 rebuilt the same fixture,
T44b bit again on a premise only *believed* written.

| pass | sites | verdict |
|---|---|---|
| statement guards (`if is_historical(...):`) | 28 | **28 applied / 28 killed / 0 survived** |
| comprehension filters (`if not is_historical(...)`) | 8 | **8 applied / 8 killed / 0 survived** |

Every historical-flow guard in the tree is reached by a test that dies when the guard is dropped.

### F-12.9 · the GENERATOR skipped 8 of 36 sites, and they were the highest-risk 8
Generated mechanically rather than hand-listed — precisely so a module could not go missing — and the
generator went missing instead. Its site filter required a trailing `:`, which silently dropped every
`if not is_historical(...)` **inside a list comprehension**: `credit_default_swap`, `forward_cds`,
`interest_rate_swap`, `synthetic_cdo_tranche`, `base_correlation`, `first_to_default_basket`, and two
in `yoy` — i.e. **exactly the credit and swap premium-schedule filters where the tenth shape bit all
three times.**

Caught by comparing the generator's own reported count (28) against the independent enumeration (36),
not by the clean sheet, which read `28/28 killed, 0 survived` and would have been reported as a
complete proactive sweep.

**The finding is not the skip; it is that mechanical generation needs its own completeness check.**
The sweep instrument guards against a mutation that did not *apply* (re-audit #4's applied-count rule)
and against one that applied to stale bytecode (T46), but nothing guards against a mutation that was
never *generated* — the population is the audit's judgement, and §9 deliberately keeps it so. So the
rule this earns: **a generated mutation set asserts `generated == independently enumerated` before its
verdict is read.** One line, and it is the same shape as the applied-count guard one level further
out. *(Also fixed in the second pass: a uniform `if False:` would have been a no-op on the eight
`not`-polarity sites — an inclusion filter is dropped by inverting to `if True or ...`, not by
disabling the branch.)*

### (6) The gates that enforce the gates — two pass, one finding

**6a · `main`'s protection ↔ what CI reports: CORRECT.** Protection requires exactly `["verify"]`; the
aggregator is a **single** job (no matrix), so it publishes exactly that one context, `needs:
[static, tests, slow]` with `if: always()` and an explicit result check. The enforcement-layer
can't-fail defect (Bernardo's own finding at T97) stays closed.

**6b · floor discovery is TOTAL.** `discover_test_dirs(None)` returns `L0 L1 L3 L4 L5 tooling`, which
is exactly what is on disk — nothing unenumerated, so nothing runs unfloored (T26b's defect stays
closed).

**6c · the status drift gate BITES — planted and measured.** A change planted in the *generated* block
(`Models: 999`) fails `test_the_committed_status_page_MATCHES_a_fresh_generation`; the file restored
clean. The gate is not decorative.

### F-12.8 · `verify.py tests --layer 2` reports SUCCESS over a tier it cannot run
There is **no `tests/L2`**. The products layer has 27 modules, 11 of them carrying a serialisation
round-trip, and its contract is tested *incidentally* from L4 (48 files reference `pricebook.products`)
and L0 — which is adequate coverage but leaves the per-tier run dishonest:

```
verify.py tests --layer 2  ->  dirs = [tests/L0, tests/L1]  ->  "555 passed"
```

A tier that **cannot be run** prints a success line indistinguishable from a tier that ran. That is the
charter's own "filter with no floor" shape (§9/CLAUDE.md 6): the number has to be remembered, and it is
not. **The merge gate is unaffected** — `--layer` is the local per-tier convenience and CI always uses
the full discovery — so this is an *honesty* defect in a developer tool, not a coverage hole. And
`MtMReport`, which referenced zero files by module path, **is** exercised (`tests/L4/test_mtm_report.py`,
`tests/L5/test_mixed_book_capstone.py`); the module-path grep understated it, which is itself a
reminder that a reference count is not a coverage measurement.

**Remedy options (Cowork rules):** either `--layer N` refuses when a requested tier has no directory
(the honest minimum, two lines), or `tests/L2` is created and the products' round-trips move there from
L4 (the structural fix, which also makes the layer map match the test tree). The first is this
tranche's size; the second is its own unit.

### Method note · THREE invalid mutations authored this sweep, zero wrong verdicts from the instrument
Recorded because the ratio is the point. Mine: two **semantic no-ops** (`() or PricingFailure(...)`
short-circuiting because `()` is falsy; `report.get(name, outcome)` on a key not yet inserted) and one
**stale fragment** (eight leading spaces where the source has four). Each was caught — the no-ops read
as survivors, which is the *safe* direction, and the stale fragment made the instrument refuse the
whole batch rather than report a clean sheet over the two that did apply (re-audit #4's applied-count
guard, paying for itself again). The authoring pattern is consistent: reaching for a conditional that
*looks* like a change without evaluating whether it differs. The cheap guard is to evaluate the mutated
expression once **before** trusting a survivor, which is what happened both times only *after* the
verdict.

### Candidate 3 · the three CI-measurement clauses — NO finding
Each is stated **once** in §9 (the parallel rule, the paired-and-controlled effect-size rule, the
separate-VM rule) and cross-*referenced* rather than restated — the separate-VM clause points at "the
isolation rule that follows" instead of repeating it. The CHANGELOG's higher counts are per-tranche
narrative, which is its job. One **staleness nit for your (4)**: the PR-tier clause says "~2-3 min"
where the measured PR wall-clock is now **109s**.

### The pattern across F-12.1/F-12.2/F-12.5 — worth more than the three items
All three are mine, all three from **T100**, and all three are *plumbing* around the factor/step/
tolerance machinery rather than the numerics. That tranche's measurements were careful — the orders,
the regime, the sign conventions were all derived and re-derived — and the scaffolding carrying them
was copied. The lesson is not "check for duplication" but **where to look for it: the tranche whose
hard part was numerical is the tranche whose easy part went unexamined.**

## (3) Register accuracy — COWORK, done

- **`to_go_deeper`:** current. Two T102 entries added (0542) — the commodity-spot/leg-vol/correlation
  bump (rides with the Kirk-cross-gamma / commodity-spread-desk puller from 0500) and the absent-asset
  typed refusal (flagged for this re-audit to place). The R3-open `book_risk` refusal-contract entry
  (0516) was **consumed by T99/T94** — it should be marked closed at the next pass over the file (the
  contract is settled: `CurveNotBumpable` + single-homed conversion). **Owed edit** (not done here, it
  is a register cleanup for the remediation tranche): strike or mark-closed the `book_risk`-returns-its-
  failure entry.
- **`OPEN.md`:** OI-10 open, trigger **ruled** (`T = 1e7` + the mandatory premise test, 0540) — the
  optimization tranche is queued and will close it. OI-9/8/7 (slow-test exemptions) and the three_halves
  OI-10 exemption remain open by design. Current.
- **`references.md`:** **no change this arc** — R3 is structural, oracle = the catalogue. The next
  source entry is **FX's**, pass (4) / the FX decision below.
- **`STATUS.md` curated block:** refresh by hand — the **R3 (scenario/P&L) column completes at its
  capstone entry**, and the 1.0 scorecard's "**Risk** a position → scenario/stress + P&L attribution"
  box can be ticked (greeks were R2; this closes the scenario/P&L half). **See the coverage-map finding
  in (4)** before ticking the whole "risk a position" line — the scenario/P&L *machinery* is done and
  asset-class-general, but the greek *coverage* is still equity-only.
- **Arc plans:** `R3_scenario_pnl.md` closed (R3.3 DONE, the two gaps recorded). R1/R2 closed.

---

## (4) Charter staleness + the TRACK SWITCH — COWORK, done

**Charter convergence.** The window landed several clauses; checked for staleness/tension:
- §4 **expansion-order regime-bound** (T100/0536) — live and exercised by R3.2/R3.3; not stale.
- §7 **locators** gate + **publication-boundary** default-deny (T94/T98) — both gated, both ran
  (locators caught Code's own scrub miss; the boundary is deploy-enforced). Not stale; they are
  **sweep targets** in (1.5)/(1.6), not charter edits.
- §9 **parallel `tests`** (T96) · **paired-controlled effect size** (0521) · **job-split = VM boundary**
  (T97) · **PR/`main` tier** + **`verify` aggregator** (Bernardo) — a dense cluster; (2) checks it is
  stated once, not divergently. No clause is in tension that I can see; the cluster is the window's
  charter growth and it **converged** (T101 grew it not at all — the arc-maturity signal §8 looks for).
- §10 **closing-block** clause (0519) — live; both surfaces' closings now carry only what is live.

**No new charter clause is owed from the R3 build itself** — the per-model/per-book split is a
*design* ruling (recorded in the R3 arc doc and the book_greek precedent), not a method rule, and the
obligation-not-form lesson it instances is already a §4 clause (T99). **Candidate for the sweep to
promote-or-decline:** whether the **scenario-reachability-of-a-greek** premise (a greek is only
exercised-by-scenario if some bump moves its factor — finding 3's shape) is a general degenerate-fixture
shape worth a §4 clause, or is covered by the existing "a reachable cross term, not a vacuous zero"
premise. My lean: **covered** (it is the eleventh-shape family — a vacuous-zero term — not a new shape),
decline unless the sweep finds a second instance. Ruled at the sweep, not here.

**THE TRACK SWITCH — the swing is due to the literature track, and FX is the queued arc.** R3 delivered
representation (R1) + full greeks (R2) + scenario/P&L (R3) — three structural columns. Per §1's
swing-default and the R3 arc doc, the swing is **literature**, and **FX** is the queued literature arc:
the currency-general test of everything R1–R3 built, the one untouched asset class. R4
(lifecycle / XVA-on-position) and R5 (time-series / VaR — the statistical-oracle tier) remain the
structural columns after FX.

**The coverage-map finding that the track decision must weigh (and that FX answers).** `STATUS.md`'s
detected greek column shows **greek functions for equity only** (equity: 4 greek fns + `spread_cross_gamma`;
commodity/credit/inflation/rates/volatility: **—**). So the 1.0 "risk a position *for the asset classes a
desk trades*" line is **NOT met** — the scenario/P&L and greek *machinery* is asset-class-general (it
bumps any factor, reprices any registered engine), but the analytic greek *coverage* is equity-only, and
a scenario on a non-equity book explains its P&L only through the factors a bump reaches (the finding-3
gap one level up). This is the **starving side** the coverage map flags — and it is exactly what FX
exercises: an FX book forces currency-generality of the representation *and* pulls the first non-equity
greek set, testing whether R2's greek framework is as asset-class-general as R1/R3's machinery. So the
FX swing is not only the §1 default — it is where the coverage map says the tree is thinnest. **The FX
source decision is written separately** (the arc-boundary deliverable) and needs Bernardo's interest +
an in-hand source before the arc opens.

---

## Remediation

A single test/tooling remediation tranche after the sweep (the T45/T59/T65/T94 precedent), carrying:
the register cleanup (the consumed `book_risk` refusal-contract entry), any hardening the sweep's
single-killers earn, and — if interest pulls it before FX — the **absent-asset typed-refusal** L1/L5
tranche (small; it is the one real robustness gap R3's own subject surfaced, and it slots before FX if
the coverage map agrees). The **OI-10 optimization** (`_MAX_NONCENTRALITY` 1e8→1e7 + the premise test)
is a separate small engine tranche already queued, closing the OI-10 exemption. Findings + rulings land
in this file; the audit_log row is updated when the sweep completes.

---

## (5) COWORK RULINGS — the nine findings dispositioned (0546, 2026-12-08)

Re-derived from the committed (1)+(2) section during the sweep, ruled at the 0545 handoff. **Nine
findings, zero shipped mispricing, the IP boundary intact.** Two remediation tranches + `to_go_deeper` +
three charter edits.

**T103 — the scenario failure-as-value contract (src L1/L5 + tests; the one with teeth).** Spec
`docs/tranches/103_scenario_failure_contract.md`. Folds three findings that are one hole:
- **F-12.6** — the vacuous `all()` over zero models that raises where `scenario_value` promises a value.
  Fix: refuse only when models existed and none accepted, **return not raise**, defer the empty-assignment
  case to `value()`'s diagnosis.
- **F-12.7** — the uncovered base-refusal early-return shielding the absent-asset `KeyError`. Fix + covering
  test.
- **T102 finding 4** — the absent-asset **typed sibling** at the L1 narrowing (the `CurveNotBumpable`
  pattern), tolerated per-trade, refused/returned per-book, loud at the single-trade path.

**T104 — the test/tooling + cleanup remediation.** Spec `docs/tranches/104_reaudit12_remediation.md`.
- **F-12.3 + F-12.4** — the IP guard: derive the `show_docstring_*` set from the installed handler, assert
  all false (second killer + closed domain in one). Latent not live.
- **F-12.1 / F-12.2** — single-home `applied_to`'s tolerance onto `where_applicable`; de-duplicate the
  byte-identical `_shifted`. §6 cleanup; refusals stay separate (T100 both-directions).
- **F-12.5** — extract the factor+differentiation-scale partial so `_second_difference` cannot hardcode
  `_SPOT_BUMP`. Not `Axis` (§6).
- **F-12.8** — **two-line remedy**: refuse an absent `--layer` tier. The `tests/L2` restructure is
  **declined → `to_go_deeper`** (products covered incidentally; a dedicated tier is
  completeness-for-its-own-sake until a pull wants it).
- **F-12.9** — the §9 charter clause (generated == enumerated before verdict) + the instrument fix in
  `mutation_sweep.py`.

**Charter edits (made 0546; §1/§9 are Bernardo's — his to ratify on merge):**
1. **§9 new clause (F-12.9)** — a *generated* mutation set asserts `generated == enumerated` before its
   verdict is read (the applied-count guard one level out, in the generator).
2. **§9 staleness** — PR-tier "~2-3 min" → "~109s measured (re-audit #12)".
3. **§1 staleness** — "FX is the literature arc after R1" → "after R3".
   F-12.4's "reads only what the config contains" is the satisfied-clause family (F-5.3) — an instance,
   remedied in T104, **no new clause**.

**`to_go_deeper` addition:** a dedicated `tests/L2` tier for the 27 product modules (F-12.8's declined
restructure) — pulled only if a product-layer gap ever wants a per-tier run; products are covered from
L4/L0 today.

**Order:** T103 → T104 (re-audit #12 **closes** on T104's merge) → the queued OI-10 tranche → **FX**. The
`to_go_deeper` entries from T102 (the commodity-spot bump; the absent-asset typed refusal) — the latter is
now **consumed by T103**; strike it from `to_go_deeper` at the T103 handoff. Passes (3) and (4) above stand
as written at scope time, with the two §1/§9 staleness nits now actioned.
