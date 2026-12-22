# Re-audit #13 — the FX literature arc close (the first LITERATURE-arc re-audit since the structural run)

**Trigger:** both — the **FX arc close** (T109–T115) *and* the **11-tranche cadence** (T105–T115 since #12
at T102/remediated T104). **Tree:** `main` at v0.117.0, floor 3775, FX arc complete. **Scope set by Cowork
here;** passes (1) oracle power and (2) consistency/duplication are **Code's execution** from the
`analysis/` worktree against current `main` (§9 independence); (3) register accuracy and (4) charter
staleness + the track switch are **Cowork's** and are below.

Re-audits #10/#11/#12 were the three structural arcs (R1/R2/R3). **#13 is the first literature-arc re-audit
since**, so the sweep targets a book-grounded arc's closed forms and transcriptions, not catalogue anchors.
Every count is parser-/instrument-derived with its command; the committed `tests/tooling/mutation_sweep.py`
runs it, a `0`-survivors read only against a full applied count with per-mutant bytecode invalidation and the
`generated == enumerated` guard (F-12.9).

---

## (1) Oracle power — sweep scope (Code executes; targets oldest-first, highest-value first)

1. **The FX arc's load-bearing closed forms and transcriptions.**
   - **The domestic/foreign measure symmetry (FX1)** — the arc's signature requirement oracle. Mutate the
     scaling / swap the domestic-vs-foreign curve assignment; must die (it read 0.0 at build).
   - **The (3.22) centred-smile reading (FX3)** — mutate to the printed (uncentred) form and to centre-on-
     forward; both died at build (5 and 4). Re-run — this is a **source-misprint correction**, the kind a
     later refactor can silently revert.
   - **The dual rho (FX4)** — conflate the two rhos / drop the foreign one; must die (the FX structure with
     no equity analogue). Confirm `r_d ≠ r_f` fixtures separate them.
   - **The premium-adjusted delta branch (FX2)** — mutate the peak/falling-branch selection and the refusal-
     above-peak; the map is not single-valued, so the branch logic is load-bearing.
   - **The CIP forward and FX put-call parity (FX1)**; **the smile recovery's uniqueness/monotonicity floor
     (FX3)**; **the capstone's composition + the FD cross-term (FX5)**.
2. **Proactive invariant-6 across every module with a historical-flow filter — now including the FX engines
   AND `fx_greeks`.** FX5's sweep found the settled oracle reached the *engine* guard but not the *greek-
   layer* guard (closed in-tranche); confirm both paths hold tree-wide, and that the fix did not leave a
   single-killer. This is the standing proactive run (the tenth-shape rule), extended to the FX surface.
3. **The T33b input-population degeneracy (FX4's projection-curve survivor)** — confirm the projection-curve
   fixture closes it and a dropped-offset mutation now dies.
4. **The oldest tree + the single-killer table** — the standing regression (F-1.2 drop-ψ, the numéraire
   divisor now at 16, T25's promoted formula, the previously-shipped-hole second killers). Full-tree, not
   just the FX arc (re-audit #1's lesson — the signature defect lives in the oldest instrument).

## (2) Consistency & duplication — scope (Code measures; candidates named)

- **The three FX bumps vs the equity bumps.** `fx_spot_bump` (a factory keyed by pair) mirrors
  `equity_spot_bump` (keyed by asset) — a shared *shape*; measure whether it is duplicated or already
  single-homed, and confirm `currency_curve_bump`-as-sibling-of-`curve_bump` (the §6 T114 ruling) has not
  drifted.
- **FX vanna/volga NOT built — the rule-of-two with equity's is NOT yet triggered.** FX5 showed the FD
  attribution consumes no analytic cross-greek, so nothing present wants FX vanna/volga (§6). Record that
  the rule-of-two is pending a real consumer, not overdue.
- **The shared Black core** (`black_price`/`black_delta`/`black_gamma`/`black_vega`) now reused across
  equity, commodity and FX — confirm no divergence crept in (the F-11.1/F-12.2 drifted-duplicate shape).
- **`FXSmile`/`fx_delta`/`fx_greeks` vs their equity analogues** — any accidental duplication.

## (3) Register accuracy — COWORK, done

- **`references.md`:** `CLARK-2011-FX` `worked-from` (ch 2 valuation, ch 3 conventions/smile), with the
  (3.22) misprint logged and the "not the greeks source" note; `WYSTUP-2006-FX` `worked-from` (§1.2.3 the
  greeks, §1.2.6/3.3 the cross-check). Both bodies now match their headers — the body/header gate (T113)
  enforces it, so this pass is gate-backed for the first time. **Current.**
- **`to_go_deeper.md`:** the FX entries — SABR smile interpolation (FX3), the smile-surface scenario shock
  (FX5), `strike_from_delta`'s refusal-diagnosis at extreme variance (FX3), the cross-payout book (FX5),
  the commodity-spot bump (T102), the Kirk struck-spread cross-gamma (0500). The **absent-asset typed
  refusal** (T102 finding 4) was **consumed by T103** — confirm it is struck or marked closed (it should
  not still read open). **Owed check at the sweep.**
- **`OPEN.md`:** OI-11 (slow bunching, ledger — ruled to stay, not §9), OI-12 (vix `slow-test-exempt`), OI-7
  (`MarketSnapshot` fields-exempt — the FX spot joined the aggregate, as OI-7 anticipated). **Current.**
- **`STATUS.md` curated scorecard:** refresh — the detected greek column now carries an **fx** row (5 fns),
  so the coverage map's equity-only gap is **no longer true**; the "risk a position" line is demonstrated
  **end to end for FX** (price + greeks + scenario/P&L), the first asset class carried the whole way. The
  "Desk-complete" box stays unchecked (greeks are equity + FX; rates/credit/commodity/inflation/vol still
  "—"), but the gap is now *per-class greek pulls*, not a missing framework. (Refresh is re-audit #13's (4)
  work; noted here so the sweep's register pass picks it up.)
- **Arc plans:** `fx_arc.md` closed (all five DONE). R1/R2/R3 closed.

## (4) Charter staleness + the TRACK SWITCH — COWORK, done

**Charter converged this arc — the maturity signal.** FX added **no new charter clause**: the
obligation-not-form clause (§4) took **three** confirming instances (FX2 invertibility, FX3 recovery, FX5
the vanna-pull-that-didn't-arise) and needed no change — it is now the arc's most-exercised clause, proven,
not grown. The source-anchor-grep discipline (FX4's Clark-ch-2 miss) is the established §5/§10
read-before-asserting rule, behavioural, logged in the register. The only charter-adjacent growth was the
T113 body/header gate (extending §7/§9's references gate) and the ledger entries OI-11/OI-12 — no new §-law.
Nothing stale or in tension that I can see.

**A Cowork-discipline observation for the record (not a clause).** My specs made **three** anchor misses
this arc — FX2's invertibility *form* (an oracle the math doesn't supply for 2 of 5), FX4's "Clark ch 2"
for greeks that live in Wystup, FX5's "≥2 pairs" a representation constraint forbids — and the **build-
raises-it loop (§10) caught every one**. That is the two-surface split working as designed, but three in
one arc says the front-line grep is mine to tighten: before handoff I verify (a) a cited **source section**
by opening it, (b) a cited **prior capability** exists, and (c) a book's shape is **representable**. The
obligation-not-form framing contained each miss (none reached code), which is why they cost a spec edit and
not a defect — but the cheaper place is step 1. Recorded, behavioural, no clause.

**THE TRACK SWITCH — back to STRUCTURAL: R4 (lifecycle / XVA-on-position).** FX was the literature swing;
per §1 the swing returns to structural, and **R4 is the queued structural arc** — the position starts to
*remember* (settlements, exercise, amortisation, XVA on a live book over time, not single-trade CVA). **The
coverage map does not override the default:** greek coverage is now equity + FX, still thin across the other
classes, but that is **per-class greek pulls (product-pull)**, not a starving *structural* side — and R4/R5
are the only remaining *structural* columns, both named in the 1.0 purpose (lifecycle, and the statistical-
oracle tier). So the structural swing stands. **R5 (time-series / VaR — the §4 statistical-oracle extension)
is the last column after R4.** *(Bernardo owns §1 and may redirect — e.g. to keep pulling per-class greeks
if a specific desk is the near-term target; flagged, not assumed.)*

---

## Remediation

A single test/tooling remediation tranche after the sweep (the T45/T59/T65/T94/T104 precedent), carrying any
hardening the sweep's single-killers earn and the register cleanups (the consumed absent-asset entry, the
STATUS scorecard refresh). Then the track opens **R4** — its arc plan and first spec are mine at that point.
Findings + rulings land in this file; the audit_log row is updated when the sweep completes.
