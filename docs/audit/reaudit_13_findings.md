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

### (1) MEASURED — Code, the FX-arc sweep

**The harness, because two guards earned their keep before a single verdict was read.** Run from a
`git worktree` at `main` (§9 independence) — *not* `git archive`, whose missing `.git` collapsed the
tracked-file gates at an earlier re-audit — with `PYTHONPATH` on the worktree's `src`. That second
point is load-bearing: the venv's editable install otherwise resolves `pricebook` to the **main
repo's** `src`, so every mutation would have been applied to a tree the interpreter never read. It was
**verified by mutating a worktree file and confirming it bites** (7 failures, then a clean restore)
before the sweep ran.

Two things the instrument caught that care did not:
* **The verified-baseline guard refused the first run.** The test list named `tests/L2`, which **does
  not exist** (F-12.8, re-audit #12 — the absent tier the `tests` gate was taught to refuse rather
  than silently skip). pytest collected nothing, exit 4, and the guard stopped the sweep instead of
  scoring ten mutants against an empty baseline. A false clean sheet avoided by the instrument.
* **Line numbers are now resolved by CONTENT, not typed.** Every mutation names a fragment and the
  harness finds its line, so a stale number cannot silently mis-target — the failure mode that cost
  an "applied 12/13" at T111 and a "9/9 → 5/6" at T115.

**Result: applied 10/10, killed 10, survived 0 — and no single-killers (minimum 2).**

| mutation | killers |
|---|---|
| FX1-b: the premium currency is the BASE — breaks the measure symmetry | **20** |
| FX1-a: the CIP forward INVERTED (domestic/foreign swapped) — the arc's signature defect | **17** |
| FX3-a: (3.22) reverted to the PRINTED uncentred form — the source-misprint correction undone | 5 |
| FX3-b: the smile centred on the FORWARD instead of the ATM strike | 5 |
| FX4-a: the DOMESTIC rho discounts with the foreign factor — the dual rho conflated | 5 |
| T33b-a: the single-currency bump leaks across DISCOUNT curves | 4 |
| FX2-a: the premium-adjusted branch boundary is the FORWARD, not the peak | 3 |
| I6-a: the FX ENGINE's invariant-6 guard bypassed | 3 |
| I6-b: the FX GREEK LAYER's invariant-6 guard bypassed (FX5's catch) | 2 |
| T33b-b: the single-currency bump leaks across PROJECTION curves | 2 |

**F-13.7 — the (3.22) source-misprint correction is protected, which was the specific worry.** Cowork
scoped it because "a later refactor can silently revert" a correction to a printed formula: reverting
δ to Clark's uncentred form dies to **5** tests and centring on the forward instead of the ATM strike
dies to **5**. The correction is defended from both the obvious revert and the plausible near-miss.
**No action.**

**F-13.8 — FX5's in-tranche hardening holds, and neither invariant-6 path is a single-killer.** The
greek-layer guard dies to 2 and the engine guard to 3, which is the proactive tenth-shape run extended
to the FX surface (scope item 2) returning clean on both paths. **No action.**

**F-13.9 — the T33b projection-curve fix holds, both filters.** The discount filter dies to 4 and the
projection filter to 2, so FX4's input-population fix (a projection curve per currency, plus the
mirror direction as its own test) did close the survivor and did not leave a single-killer. **No
action.**

### (1.2) MEASURED — the PROACTIVE invariant-6 run, tree-wide

**F-13.13 — F-12.9's `generated == enumerated` clause fired on its first use, and found a THIRD guard
form.** The clause was written at re-audit #12 because that generator silently dropped 8 of 36 sites —
every *comprehension* guard, exactly where the premium-schedule filters live — so a "36/36 killed"
would have been a clean sheet over 28. Here the comparison is against an **AST walk** (which cannot
miss a syntactic form, unlike a line-shape filter): **47 call sites enumerated, 46 generated**, and the
clause refused the verdict.

The missed site is `engine/inflation.py:134` —

    principal_due = not is_historical(schedule.dates[-1], vd)

— a **bare assignment**, neither an `if ...:` nor a comprehension, so beyond *both* shapes F-12.9
recorded. Dropping that guard means never excluding a historical principal, and the module's own
comment records what that costs: *"the linker was marked at 1,015,000 against a true 0 under the slip,
and nothing noticed."* Generator extended to the assignment form; 47/47 generated, and only then was
the sweep allowed to run.

**Result: enumerated 47, generated 47, applied 47/47, killed 47, survived 0.** Every
invariant-6 / historical-flow guard in `src/` is defended — the tenth degenerate-fixture shape that bit
at T40, T42 and T44b does not have a fourth instance waiting. The proactive run is now **three for
three** (re-audit #4's first run, #12's 36, this one's 47) and the count rises only because the tree
does.

**Mode: VERDICT-ONLY for these 47, deliberately, and the single-killer question is therefore
REFUSED rather than answered "none".** §9 makes counting a separate mode because a verdict run carries
`-x` and reports every kill as one `FAILED` line, so counting from it is a false-positive machine. Over
47 sites, counting costs hours (no early exit) for information this scope item did not ask: the standing
proactive run asks *has any invariant-6 guard become unguarded*, which is a verdict. The single-killer
table was measured separately in (1.4) against the entries the register actually records. A first
counting run was started and stopped once its cost became clear; the worktree was verified clean after
the kill, since a kill bypasses the sweep's `finally` restore.

**The lesson is about the clause, not this generator.** F-12.9 made the comparison mandatory precisely
because a generator's blind spot is invisible from inside it — and the proof is that the blind spot
this time was a form *nobody had seen before*, which no amount of care about comprehensions would have
caught. An enumeration that shares the generator's notion of "what a guard looks like" is not an
independent one; an AST walk does not share it.

### (1.4) MEASURED — the oldest tree and the single-killer table

**Result: applied 5/5, killed 5, survived 0 — no single-killers among them.**

| mutation | killers |
|---|---|
| OLD-e: `where_applicable`'s tolerance removed (F-12.1's single-home target) | 22 |
| OLD-b: F-1.2's dropped ψ, the YoY leg accrual | 3 |
| OLD-a: F-1.2's dropped ψ, the FIRST period (re-audit #1's only hole) | 3 |
| OLD-c: F-1.2's **sibling** site — the linker's ψ (survived all 2323 tests at re-audit #6) | 2 |

F-1.2's hardening holds on all three ψ sites, including the sibling that once survived the whole
suite. **No action.**

**F-13.10 — the single-killer table records a LABEL, not a locatable site, and that makes its counts
unreproducible. This is a defect in the re-audit instrument itself.** Found the hard way: the table's
entry reads *"T26 **Leg B** numéraire divisor"*, and on that description I mutated
`engine/swaption_mc.py`'s `annuity / numeraire_bond` — a **different** numéraire division, in a later
tranche. It read **8** killers against the **16** recorded at re-audit #12, and I was one step from
reporting a possible weakening of a previously-shipped-hole guard.

Re-run at the real site — `risk/mc_exposure.py`'s `relatives.append(value / bond_end)` — it dies to
**exactly 1** test (`TestLegBTheMartingaleIdentity::test_the_numeraire_relative_swap_value_is_a_MARTINGALE_at_every_date`),
which is what re-audits **#2, #3, #4 and #6** all recorded: *single by design*, because the martingale
identity is the whole behaviour and one assertion covers it (the T38 refusal-guard reasoning).

So #12's "now reads 16" was measured against **a different site too** — the same mis-targeting,
one re-audit earlier and unnoticed. I cannot prove which site #12 mutated, **and that unprovability is
precisely the finding**: the table exists to be a cross-re-audit regression ("was 1, now 16"), and a
count is comparable only if the *same fragment* is mutated. Five re-audits have carried this entry as
prose while nothing pinned which line it names.

**Proposed remediation (Cowork to rule):** record the **file and the exact fragment** beside each
count, so the next re-audit re-runs the same mutation rather than reconstructing it from a
description. It is the lesson the committed sweep instrument was built for, one level up — *an
obligation that is standing but uninstrumented will be re-implemented until it fails* — and the
single-killer table is the last part of the re-audit still carried as prose.

**F-13.11 — the harness lesson, recorded because it is cheap and recurrent.** Mutation line numbers
are now **resolved by content** in the sweep scripts (a fragment is named, the harness finds its
line), which removes the stale-number failure that cost an "applied 12/13" at T111 and a "5/6" at
T115. Combined with F-13.10's fix this would make a re-audit's sweep reproducible from its record
alone. **Candidate for the instrument, not built here.**

### (2) MEASURED — Code, from the `analysis/` worktree against `main`

Run independently per §9: a `git worktree` at `main` (not `git archive`, whose missing `.git` collapsed
the tracked-file gates at an earlier re-audit), with `PYTHONPATH` pointed at the worktree's `src` —
**verified** by mutating a worktree file and confirming it bites (7 failures) before any verdict was
trusted, because the venv's editable install otherwise resolves `pricebook` to the *main* repo's `src`.

**F-13.1 — the shared Black core has NOT diverged.** `black_price`/`black_delta`/`black_gamma`/
`black_vega` have **exactly four definitions, all in `models/black.py`**; `black_price` alone is imported
by 14 modules spanning equity, commodity, rates, credit and FX. No copy, no variant, no drift — the
F-11.1/F-12.2 drifted-duplicate shape does not appear. **No action.**

**F-13.2 — `risk/fx_greeks.py` imports no Black function, which is correct and worth recording.** FX4
transcribed Wystup's greeks rather than composing `black_delta`/`black_gamma`/`black_vega`, so that the
oracle examines the **two-rate adjustment** rather than restating a core verified since T5. A text grep
suggests otherwise; the matches are its own docstring explaining the choice. **No dead import. No action.**

**F-13.3 — the two spot-bump factories are a GENUINE shared shape at two instances: a candidate, not yet
an extraction.** `equity_spot_bump(asset)` and `fx_spot_bump(pair)` are the same three lines —
`factory(key) -> bump(model, size) -> _rebuilt(model, market=primitive(market, key, size))` — differing
only in the keyed L1 primitive. §6's rule-of-two *permits* an extraction here (the shape is shared, not
merely the word), while the writing-time default says to wait for the third; six saved lines against an
added indirection does not settle it either way, so this is recorded as a **candidate with a named
trigger**: the third instance is a **commodity-spot bump**, which R3.3's standing tripwire already says is
wanted (`test_a_COMMODITY_leg_cannot_be_SHOCKED_in_its_own_factor_FINDING` exists precisely to force that
conversation). Extract when it lands; not before. **Recorded, not actioned.**

**F-13.4 — `currency_curve_bump`-as-sibling has not drifted, and the distinction is load-bearing in code,
not only in prose.** `bumped_currency_zero_rates` filters by `key.currency` in **two** places (discount
and projection curves) while `bumped_zero_rates` filters in neither; the T114 §6 ruling therefore shows up
as a real behavioural difference, and the sweep's T33b-a/T33b-b pair tests both filters. **No action.**

**F-13.5 — FX vanna/volga: the rule-of-two is PENDING a consumer, not overdue.** FX5 established that
`risk/attribution.py` computes cross terms by finite-differencing `book_greek`, so nothing present
consumes an analytic FX cross-greek. Equity's `analytic_greeks.py` carries vanna/volga; FX has no second
consumer, so §6 forbids building them. Confirmed as Cowork framed it at 0582. **No action.**

**F-13.6 — `FXSmile`/`fx_delta`/`fx_greeks` carry no accidental duplication of an equity analogue.**
`models/smile.py` (T71) holds the equity/rates smile *models*; `models/fx_smile.py` holds a delta-space
interpolator and a market-strangle recovery, which share no shape with them (a parametric vol model versus
a quote-conventions calibration). `fx_delta.py` has no equity counterpart at all — an equity option has
one delta. **No action.**

**F-13.12 — a STALE `analysis/` worktree was sitting at an old commit, and §9 names that directory as
the re-audit's home "pointed at current `main`".** It was a detached HEAD from an earlier re-audit —
gitignored, so invisible to every gate and to `git status`. A future re-audit opening `analysis/` and
finding a populated tree would have reviewed **an old commit while believing it reviewed `main`**,
which is the independence pattern defeating itself. Removed (and `git worktree prune` run); it costs
nothing to recreate, and an absent directory cannot mislead where a stale one can. This re-audit ran
from a fresh worktree at `/tmp` for exactly that reason, which is a deviation from the charter's named
location worth recording: the location is not the point, **pointing at current `main` is**, and only
one of those two is checkable by opening the directory.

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

---

## (5) COWORK RULINGS — the 13 findings dispositioned (0585, 2026-12-23)

**Headline: 0 oracle holes.** FX arc 10/10 killed, invariant-6 **47/47 tree-wide**, oldest tree 5/5 with
F-1.2's three ψ sites defended. Two findings are about the re-audit **instrument**, not the library; one
Code fixed in-flight. A clean literature-arc close.

**F-13.13 — the F-12.9 clause working; no action, celebrated.** The `generated == enumerated` check I ruled
in at #12 **fired on its first use**: an AST enumeration read 47 against 46 generated, and the missed site
(`inflation.py:134`, a **bare-assignment** invariant-6 guard — `principal_due = not is_historical(...)`) was
beyond *both* shapes #12's generator knew. A generator's blind spot is invisible from inside it, which is
exactly why the clause exists; it caught a form nobody had seen, the module's own comment recording the cost
(a linker marked 1,015,000 against a true 0 under the slip). Generator extended, 47/47, verdict read only
then. The clause earned its place one re-audit after it was written.

**F-13.10 — RULED, remediation (the one that makes a FUTURE re-audit less reliable).** The single-killer
table records a **label, not a locatable site**, so a count is comparable across re-audits only by luck — and
it was not: #12's "numéraire divisor now reads 16" was measured against `swaption_mc.py`'s
`annuity/numeraire_bond` (a *different* division, 8 killers), while the real #2 site, `mc_exposure.py`'s
`value/bond_end`, is **single-by-design at 1** (as #2/#3/#4/#6 recorded). The #12 audit_log row is corrected.
Fix: **the single-killer table records the file + exact fragment per entry, instrument-emitted** (the sweep
already addresses sites positionally — the committed-instrument lesson: "a standing obligation that is
uninstrumented gets re-implemented until it fails," and this table is the last part of the re-audit carried
as prose). The format note lands in the audit_log table's own header; **not a §9 edit** (the table lives in
audit_log.md) — flagged to Bernardo if he wants it in §9. Remediation.

**F-13.12 — affirm the fix, add the guard to the instrument.** The stale `analysis/` worktree (reviewing an
old commit while believing it reviewed `main` — the independence pattern defeating itself, invisible because
gitignored) was removed in-flight. The durable fix: **the sweep asserts its worktree HEAD equals `main`
before trusting the review** — the location is named in the charter, but *pointing at current `main`* is the
load-bearing part and the only one checkable. Remediation (the sweep instrument).

**F-13.3 — the two spot-bump factories: a MADE §6 decision, not a default deferral.** `fx_spot_bump(pair)`
and `equity_spot_bump(asset)` share a genuine shape (a keyed factory wrapping a `bumped_<class>_spot`
rebuild) at two consumers — rule-of-two's decision point. The decision, made here: **extract at the
named-imminent third** (the commodity-spot bump, already R3.3's tripwire target), because the third settles
the generic's degrees of freedom (what varies beyond the key type and the `bumped_fn`); the trigger is
mechanical (that tranche extracts the shared factory). Recorded as a decision with a reason, per §6's
"whether it generalises is decided at the second real consumer" — decided, deferred one step, not punted.

**(2)'s six no-action findings affirmed:** the shared Black core has not diverged (4 defs, one home, 14
importers across five classes), `fx_greeks` transcribes Wystup (imports no Black), `currency_curve_bump`-as-
sibling is behaviourally real, FX vanna/volga pending a consumer (not overdue), no FX/equity smile
duplication.

**Remediation = one test/tooling tranche** (the T45/T59/T65/T104 precedent): F-13.10 (the locatable-site
single-killer table + the audit_log header note), F-13.12 (the worktree-at-`main` assertion in the sweep),
and the register cleanups (strike the T103-consumed absent-asset `to_go_deeper` entry; the STATUS curated
"FX in progress" note → "equity + FX, FX carried end-to-end"). Then the track opens **R4** — its arc plan
and first spec are mine.
