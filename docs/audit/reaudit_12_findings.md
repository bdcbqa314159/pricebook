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
