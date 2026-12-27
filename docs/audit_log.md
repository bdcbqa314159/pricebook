# Audit log — the periodic whole-tree re-audit

Charter §9: a full re-audit **every 11 tranches, and at each arc close**, run with independence (the
`analysis/` read-only copy + `AUDIT_FINDINGS.md` pointed at current `main`). It targets what the
per-push gates cannot — oracle power (a full-tree mutation sweep), cross-tranche consistency and
duplication, register accuracy (`to_go_deeper`/`OPEN`/`references`/arc plans), and charter staleness.
Findings are ruled by Cowork and become tranches or ledger entries.

This file is the **counter**, so the trigger is mechanical, not remembered. **The summary table below is
the counter** — it carries every re-audit's `(version, tranche, findings-file)` row and is current through
the latest. The per-re-audit **prose narratives** further down stop at #4 **by design**: from re-audit #5
on, each re-audit's full write-up lives in its own `docs/audit/reaudit_0N_findings.md` (the row's pointer),
not inline here. So the prose ending at #4 is **not** staleness — read the table, not the narrative tail,
to compute the cadence. *(Recorded after two consecutive misreads, 0413/0414, both computing the counter
from the narrative tail instead of the table.)*

**Recording a single-killer: file + exact fragment, instrument-emitted (ruled 0585, F-13.10).** A
single-killer entry is a **cross-re-audit regression** — "was 1, now 16" — and a count is comparable only
if the *same fragment* is mutated. A **label is not a locatable site**: for five re-audits the entry
*"T26 Leg B numéraire divisor"* was carried as prose, and at #13 that description was read as
`engine/swaption_mc.py`'s `annuity / numeraire_bond` — a **different** numéraire division, 8 killers
against the 16 recorded at #12 — one step from reporting a false weakening of a previously-shipped-hole
guard. At the real site (`risk/mc_exposure.py`'s `relatives.append(value / bond_end)`) it dies to exactly
**1**, which is what #2/#3/#4/#6 all recorded: single **by design**. The #12 figure was measured against a
different site too.

So a row carries `path:line`, the exact fragment, the count and the label, and it is **emitted by the
sweep** (`SweepResult.single_killer_sites()` / `SingleKillerSite.as_row()`), never retyped — the
committed-instrument lesson one level up: *a standing obligation that stays uninstrumented gets
re-implemented until it fails*, and this table was the last part of the re-audit carried as prose.

**And the independence half is now asserted, not described (F-13.12).** §9 says the review tree points at
current `main`; a **stale** `analysis/` worktree was found at an old commit, gitignored and so invisible to
every gate, which would have had a reviewer reviewing an old commit while reporting on the current one. A
review sweep now declares itself (`Verdict(reviewing=True)`) and the instrument **refuses a tree that is
not at `main`, naming the branch it found**. Opt-in by necessity: the same sweep runs inside an ordinary
tranche on a feature branch, so an unconditional check would refuse every per-tranche run.

| re-audit | at version | tranche | findings | notes |
|---|---|---|---|---|
| — | — | — | — | mechanism established 2026-11-07 (cadence 11, Bernardo). |
| #14 (**scope set — Code's (1)/(2) PENDING**) | v0.123.0 | T122 | **scope below; sweep not yet run** | **R4 lifecycle/XVA-on-position arc close** (T117–T122; the **fourth structural-arc** re-audit, R1/R2/R3/R4 = #10/#11/#12/#14, with #13 the FX literature swing between). Arc-close trigger (cadence also stands, T116–T122 since #13). Cowork scope + passes (3)/(4) done here: register **current** (no new source — structural arc, oracle = the verified catalogue, reusing the XVA/exposure surface; `PAGES`/`KROESE` correctly still `in-hand`; the 0596 redundant-enforcement watch struck→§4 clause; R4.3 routes 2/3 in `to_go_deeper`; STATUS 1.0-scorecard refresh owed — R4 built, R5 the last open column); charter **converged** — the two advances (§2 L6 through-line, §4 redundant-enforcement) landed *during* R4, both at their **fourth instance**, and obligation-not-form took three more confirming instances (R4.1/R4.4/R4.5) with no new clause. **(1) sweep scope set, highest-value first:** the **L6 through-line** (exposure/market/decision/netting-set all as inputs — the shell SELECTS, never computes; the fixing-moves-the-mark-not-the-exposure witness run first), the XVA-on-position requirement+magnitude oracles (netting benefit, exact one-trade reduction + offsetting companion, absolute-level protection leg, FVA two-channel + clean-mark-not-total compounding), conservation-as-first-order-limit + "shrinks is not a law", **proactive invariant-6 now STATEFUL** (the 0596 non-zero-opening-state premise, observe-once, the F-12.9 guard over L6's comprehension guards), the 12th degenerate shape (position/identity), the redundant-enforcement family's first sweep, oldest tree + the instrument-emitted single-killer table. **(2)** candidates: does L6 duplicate an L5 computation (the through-line's duplication corollary), the netting aggregation reusing vs re-implementing the single-trade XVA, the `exercise_decision` extraction drift. **(4) TRACK SWITCH → structural R5 (time-series/VaR), the LAST structural column** — the literature swing is overridden by the coverage map (1.0 needs the distribution-over-repricings risk dimension R5 is), and **opening R5 is itself a §4 ruling** (the statistical-oracle tier `out_of_method` has held open since the XVA arc) — the §4 edit + R5 arc plan are the boundary artifacts, written separately. Bernardo owns §1 and may redirect to literature. Scope + findings → `docs/audit/reaudit_14_findings.md`. |
| #13 (**complete** — remediated T116, v0.118.0) | v0.117.0 | T115 | **13 findings, 0 oracle holes** (FX arc 10/10 killed, inv-6 **47/47** tree-wide, oldest tree 5/5; two findings about the re-audit *instrument*, one fixed in-flight) | **FX literature-arc close** (T109–T115; the **first literature-arc re-audit since the structural run** R1/R2/R3 = #10/#11/#12). Both triggers: arc close **and** the 11-tranche cadence (T105–T115 since #12). Cowork scope + passes (3)/(4) done 0582: register current (FX sources `worked-from`, bodies now gate-backed by T113; the consumed absent-asset `to_go_deeper` entry flagged for strike; STATUS scorecard refresh owed — the greek column now has an **fx** row, so the equity-only coverage gap is closed and FX is the first class carried end-to-end). Charter **converged** — FX added **no new clause**; obligation-not-form (§4) took three confirming instances (FX2/FX3/FX5) and grew not at all. **Sweep scope set oldest-first:** the FX closed forms + transcriptions (the domestic/foreign measure symmetry, the (3.22) centred reading, the dual rho, the premium-adjusted branch), proactive invariant-6 extended to the FX engines **and** `fx_greeks` (both paths — FX5's greek-layer gap), the T33b projection-curve fix, the oldest tree + single-killer table. **(2)** candidates: the FX bumps vs equity bumps, the shared Black core across three asset classes, FX vanna/volga's rule-of-two **pending a consumer** (not overdue). **(4) TRACK SWITCH → structural R4 (lifecycle/XVA-on-position)**; coverage map does not override (thin per-class greeks are product-pulls, not a starving structural side); R5 (time-series/VaR) the last column. Cowork-discipline note: three spec-anchor misses this arc, all caught by the §10 build-raises-it loop — front-line grep is mine to tighten. **Sweep (Code, 0583/0584): FX arc 10/10 killed (premium-currency-as-base 20, CIP-inverted 17, (3.22)-printed-form 5, centre-on-forward 5, dual-rho-conflated 5); inv-6 tree-wide 47/47 — and F-12.9's `generated==enumerated` clause FIRED on first use (AST-enumerated 47 vs generated 46; the miss was `inflation.py:134`, a bare-assignment invariant-6 site beyond both shapes #12's generator knew — generator extended, verdict read only then); oldest tree 5/5 (F-1.2's three ψ sites held); (2) six findings no-action + one candidate. 0 oracle holes.** **Ruled (Cowork, 0585):** F-13.13 is the F-12.9 clause working (no action, celebrated); **F-13.10** the single-killer table records a label not a locatable site (so its cross-re-audit counts are unreproducible — the #12 "16" above corrected) → the table records file+exact-fragment, instrument-emitted → **remediation**; **F-13.12** the stale `analysis/` worktree (fixed in-flight) → the sweep asserts worktree-HEAD==main → **remediation**; F-13.3 the two spot-bump factories a made-§6-decision: extract at the named-imminent third (the commodity-spot bump), not a default deferral; (2)'s six no-action affirmed. Remediation = one test/tooling tranche; then R4 opens. Scope + findings → `docs/audit/reaudit_13_findings.md`. |
| #12 (**complete** — remediated T103/T104, v0.106.0) | v0.104.0 | T102 | **9 findings, 0 shipped mispricing (IP boundary holds; 36/36 inv-6; oldest tree thickened)** | **R3 scenario/P&L arc close** (T94–T102, the **third structural-arc** re-audit; arc-close trigger, counter at 9). Cowork scope + passes (3)/(4) done 0542: register current (two T102 `to_go_deeper` gaps; OI-10 trigger ruled); charter **converged** (the T94–T98 clause cluster — §4 expansion-order, §7 locators + publication-boundary, §9 parallel/paired-controlled/job-split/PR-main-tier, §10 closing-block — all live, T101 grew it not at all). **Sweep scope set oldest-first:** R3.1/R3.2/R3.3 structural anchors (isolation, composition interaction, the residual rate + wrong-greek-breaks-it, additivity on the inert trade), the **IP-critical T98 publication oracles swept hardest** (allow-list, no-source-content, locators — a false green is a copyright leak), the CI-measurement gates-that-gate-gates, proactive invariant-6, oldest tree, the R-track standing premise (third consecutive set). **(2)** named target: the per-model/per-book split as a `book_greek`↔`Scenario` rule-of-two. **(4) TRACK SWITCH → FX** (literature swing, §1 default) — and the **coverage map agrees**: greeks are **equity-only** detected, so the 1.0 "risk a position *for the asset classes a desk trades*" line is unmet and FX is the thinnest-side pull. FX source decision written separately (CLARK-2011-FX primary + WYSTUP-2006-FX, both registered `in-hand`; FX arc plan `docs/fx_arc.md`). **Sweep (Code, 0545): A 7/7, B 5/5, B2 2/3 (1 survived → F-12.7), C 6/6, inv-6 36/36 — IP boundary held under all four copyright-leak attacks, the chord-delta R3.2-d died to 5, the #2 numéraire divisor single-killer ~~now reads 16~~ **[CORRECTED by F-13.10, #13: the "16" was measured against the WRONG fragment (`swaption_mc.py`'s `annuity/numeraire_bond`, a different division); the REAL #2 site, `mc_exposure.py`'s `value/bond_end`, is single-by-design at 1, as #2/#3/#4/#6 recorded — the single-killer table's label was not a locatable site].** **Ruled (Cowork, 0546):** F-12.6/12.7 + T102 finding-4 → **T103** (the failure-as-value contract, src); F-12.1/2/3/4/5/8/9 → **T104** (test/tooling + cleanup); F-12.8's `tests/L2` restructure declined → `to_go_deeper`; three charter edits (§9 F-12.9 generated==enumerated clause, §9 PR-tier 109s, §1 FX-after-R3). Findings + rulings → `docs/audit/reaudit_12_findings.md`. |
| #1 (**complete**) | v0.27.0 | T22 | **2 HOLES + 1 MED + 3 LOW** | first re-audit, Jäckel arc close, whole tree T1–T22; run independently of the builder from two fresh contexts (Code built all 22), findings → `docs/audit/reaudit_01_findings.md`, ruled by Cowork. See below. |
| #2 (**complete**) | v0.35.0 | T29 | **CLEAN — 0 holes + 1 LOW (fixed)** | **XVA arc close** (arc-boundary trigger, not the cadence counter — eight tranches since #1). Whole tree **T1–T29**, independent. No oracle holes, no silent weakening from the XVA refactors, charter clean; one LOW (stale conventions-register summary) fixed in place. Findings + rulings → `docs/audit/reaudit_02_findings.md`. |
| #3 (**complete**) | v0.44.1 | T37 | **CLEAN src — 0 holes; 2 blind oracles (fixed T37)** | **equity & hybrids arc close.** Whole tree T1–T36b; oldest-first. No `src/` defect; the τ=1 degeneracy bit a second and third instrument (F-3.1 bootstrap, F-3.2 vol surface — blind oracles, test-only fix at T37). Mechanical τ=1 guard assessed and declined (dynamic, 7-of-14). One charter edit (§9 gateability boundary). `docs/audit/reaudit_03_findings.md`. |
| #4 (**complete**) | v0.52.0 | T44b | **5 blind oracles (fixed T45); 0 src defects** | **credit-derivatives arc close.** Register + charter passes clean (OKANE + CREPEY stale headers fixed; CREPEY stale since #2, missed twice). The proactive invariant-6 sweep's **first run found 5 holes** (F-4.1…F-4.5 — expired-option bypasses + YoY comprehensions), all blind oracles, remediated test-only at **T45** (v0.52.1). `docs/audit/reaudit_04_findings.md`. |
| #5 (**complete**) | v0.55.0 | T49 | **3 blind oracles + 1 shipped defect (OI-4); all remediated T50–T53** | **volatility-surface arc close.** Sweep 71/68/3: the proactive invariant-6 run clean (23/23), three blind oracles F-5.1/5.2/5.3 (put arms + a Dupire-band discounting hole), and **OI-4** — a negative Heston/SVJ price on `main` since T33, mapped to a quoted strike. Remediated: **T50** (OI-4 adaptive truncation, closed), **T51** (the three hardenings, test-only), **T52** (the mutation sweep committed as an instrument, which found a 4th instrument clause on its first run), **T53** (φ-across-strikes, closing OI-5). `OPEN.md` empty on T53 merge. MM-I single killer → re-audit #6. `docs/audit/reaudit_05_findings.md`. |
| #8 (**complete** — remediated T73, v0.75.0) | v0.74.0 | T72 | **7 findings, 1 real blind oracle (F-8.6) + 1 dead surface + 5 thin previously-shipped oracles; 0 src defects** | **single-curve short-rate arc close** (T66–T72, `MCINERNEY-ZASTAWNIAK` revisit). Cowork register + charter passes done: MZ `worked-from`, **`BROCKHAUS-2016` now cites the CEV caplet** (MZ §8.3 is figure-only — recorded so not re-sought), the **Brockhaus §6.1 misprint logged** (first source *correction* in the project), arc plan closed, charter **clean and converged** (two advances in T66/T67, then T68–T72 grew it not at all). Sweep scope set oldest-first: **proactive invariant-6 FIRST and load-bearing — the tenth shape bit a FOURTH time at T72** (a premise written-but-wrong with `abs()` on an OTM fixture); the arc's reduction anchors (T66/T67 rate-in-a-regime per model); **the CEV reconstructed-formula anchor set** (requirement oracles + reductions + committed MC, swept hardest — misprint-corrected); the HJM drift requirement; MM-I re-run; full tree. **(2) duplication has a named target: C16's strip walk** across the four caplet engines (rule-of-two overdue; the extraction gives C16 its missing structural guard). **Code's (1)+(2) DONE:** four sweeps, **68 applied / 63 killed / 5 survived**. Invariant-6 **32/32, clean** — the option-bypass-needs-ITM shape has no live instance and T72's two-way close holds (2 killers) — but **18 of 32 guards are single-killers, five of them guarding the previously-shipped holes F-4.1…F-4.5** (T45 closed each with one test; §9's second-killer preference for shipped holes was never applied, and the standing table never recorded them) → **F-8.3**. The arc's anchors are thick (Vasicek's variance integral 34, G2++'s `ρ` 19/4, the HJM drift sum 5, MM-I re-measured at 2 each — T59 holds) with one survivor, **F-8.4** `VasicekParams.long_run_mean`, **dead surface** (zero consumers in `src/` or `tests/`). The CEV anchor set is thick and single-killer-free (printed defects 15/9; the three requirement-passing interior variants 13/12/17) but carried **F-8.6 — a REAL BLIND ORACLE in T72**: `pytest.approx(x, rel=…)`'s undocumented default `abs=1e-12` made a survival of **exactly 0.0** pass against a 1e-32 truth, so the mutation restoring the T20a/OI-3 defect survived the tranche's own native-survival test; remedy `abs=0.0` measured at **0 → 7 killers**. Plus **F-8.7** a proved equivalent mutant (588 bit-identical combinations), **F-8.5** a non-probe, **F-8.1** `to_go_deeper` missing the arc's T71/T72 routes while two artifacts said otherwise (closed by Code; the ch-8.5 bin raised as a §1 ruling), and **F-8.2** the sweep instrument stranding a mutation in `src/` on a hard kill — **twice in this sitting**, once corrupting Sobol's Gray code. Full tree (T1–T37 + the T25 formula T71 rehomed) **12/12 clean**, and the promotion *strengthened* T25: 59 and 52 killers → **F-8.8**. **(2) duplication measured:** C16's strip walk — 8-engine skeleton, 5 byte-identical filter lines, 3 `CapletPeriod` builds, 3 forward-variance expressions; HW shares the walk and not the variance; the three `NominalCap` engines are the sound scope and all eight are not (§6's leg-vs-YoY-leg line). Findings → `docs/audit/reaudit_08_findings.md`. |
| #7 (**complete**) | v0.66.0 | T64 | **1 blind oracle (fixed T65); 0 src defects** | **commodity-options arc close.** Cowork register + charter passes clean (`CLARK-2014` worked-from, arc plan closed, to_go_deeper routes recorded, charter clean — one arc advance, §4's obligation-not-form clause). Sweep scope set oldest-first (proactive invariant-6; the arc's new closed forms; MM-I; full tree). **Sweep 77 applied / 76 killed / 1 survived:** the invariant-6 run clean (31/31 across 23 modules), the arc's closed forms all pinned — **zero single-killers**, 10–38 killers each, the T43 magnitude mutation `ρ→ρ²` dying to 18 (both correlation instruments bite). The one hole **F-7.1** (a blind oracle fifteen tranches old: `reference_level`'s hard-coded `days_in_month=30`, invisible because the one pointwise fixture read a 30-day month *and* its reference wrote `/30` too — §4 independence satisfied formally, blind to the coincidence). Plus **F-7.2** four byte-identical ascending-time-grid guards (duplication), **F-7.3** the single-killer count hand-rolled beside the committed instrument (a timeout corrupted a baseline mid-mutation), **F-7.4** a non-probe (no action). **Remediated at T65** (v0.67.0, one test/tooling-only tranche): F-7.1 closed with a bracketed Feb/31-day fixture whose reference *derives* the month length; F-7.2 extracted to `foundation/time_grid.py` (guard-only, all four consumers tested); F-7.3 folded into the sweep instrument as a separate counting mode (its own known-answer tests then caught a *second* defect — counting from the `-x` verdict run would call every kill a single-killer, the false-positive mirror). Two charter clauses (§4 eleventh degenerate-fixture shape, §9 instrument single-killer ownership). `docs/audit/reaudit_07_findings.md`. |
| #11 (**complete** — remediated T94, v0.96.0) | v0.95.0 | T93 | **6 findings; sweep clean, 1 src defect (F-11.6) found at remediation** | **R2 greeks arc close** (T87–T93) — the **second structural-arc** re-audit. **Sweep 59 applied / 56 killed / 3 survived / 0 errored — zero src defects, the eleventh clean SWEEP running; but the remediation build surfaced one src defect, F-11.6, by reasoning about a zero-killer (`bucketed_curve_greek` answered `{}` where the parallel path refuses — §3.4, a number where a refusal belongs; folded into T94). Method lesson: a zero-killer's first question is reachability, not "add a fixture".** **Target A (the property-for-value shape across the greek surface) came back CLEAN** — seven sibling-greek mutations all died, so T93's 3-in-1 was local to its report rows and the shape earns **no §4 clause** (covered by T43∧T12b). Target B found **F-11.1** (`_pillar_bump`'s unreachable duplicate guard — dead surface, delete) and **F-11.2** (the pillar curve-handle narrowing untested, 0 killers). Invariant-6 run 44/44, one survivor **F-11.3** (`paired_mc_spot_greek`'s settled branch untested — second consecutive R-track miss → a standing R-track premise). Duplication (2): **F-11.4** the bump-size guard (measured 10 copies/2 predicates — a *step* rejects zero, a *shift* allows it; two atoms in `foundation/perturbation.py`) and **F-11.5** the `_prepare` unwrap ×6 (single-homed via a `ParamSpec` decorator). **A charter change landed this window:** the §7 **no-locators clause** + `verify.py locators` gate (0508), whose first act caught Code's own working-tree-vs-`HEAD` scrub miss. **(4) TRACK SWITCH → R3 (scenario/P&L), FX DEFERRED** (Bernardo's build-channel ruling — repeat the structural track; "risk a position" is half-built). Findings + (3)/(4) → `docs/audit/reaudit_11_findings.md`; remediation spec `docs/tranches/94_reaudit11_remediation.md`. |
| #10 (**complete** — remediated T87, v0.89.0) | v0.88.0 | T86 | **—** | **R1 representation & MtM arc close** (T81–T86) — the **first structural-arc** re-audit. Arc-close trigger (7 since #9). Scope 0466: sweep oldest-first with the new representation surface + the shared extracted path + the status instrument, **single-killers measured TREE-WIDE** (0465 — per-file over-reports), the **test-pricer-only axes** (accrued/SE, no production backstop — T85) and the **guard-fall-through watch** (T84) probed hardest; register pass incl. the four new `to_go_deeper` structural notes + the **curated** `STATUS.md` rows; **(4) is also the TRACK SWITCH** — confirm R2 (greeks) next, and whether the R1 standing premises graduate to §4/§9. Checkpoint `CP_representation_r1.md`. |
| #9 (**complete** — remediated T80, v0.82.0) | v0.81.0 | T79 | **1 blind oracle (F-9.5) + hygiene/duplication; 0 src defects** | **vol-derivatives arc close** (T74–T79, `KWOK-ZHENG`). Arc-close trigger (7 since #8). **Sweep 108 applied / 106 killed / 2 survived** (both F-9.5, `vix.py` quadrature span — a *regime* blind oracle at high `nc`, production correct; the invariant-6 run **76/76** vs #8's 32; **OI-3 proved not re-introducible**; the oldest tree and single-killer table all hold; zero single-killers). Duplication: **C17 `implied_carry` 7 sites/5 modules** + **F-9.3** a 4× guard. Hygiene: **F-9.1** `F401` gateable now, **F-9.2** parser-derived-counts practice adopted, **F-9.4** a non-finding, **F-9.6** a prose-named row to pin. Register + charter passes clean; **(4) carries the two-track + 1.0-purpose evolution → Bernardo's §1/§9 ruling**. Remediation = one test/tooling tranche. Rulings 0432; findings `docs/audit/reaudit_09_findings.md`. Checkpoint `CP_vol_derivatives.md`. |
| #6 (**complete**) | v0.60.0 | T58 | **6 findings, 2 real holes (both blind oracles), 0 src defects; all remediated T59** | **collateralised-discounting arc close.** Cowork register + charter passes done (T29's "collateral never increases" narrowed to a plausibility check — §4 floor rule on an oracle's own description; LICHTERS header closed). Sweep scope set oldest-first, proactive invariant-6 first, **the single-curve design invariant's reachability a NEW named sweep** (its failure is silent, T33b), **MM-I's owed second killer the highest-value single-killer target**, OI-6 a candidate to close in the remediation. **Sweep 76 applied / 74 killed / 2 survived:** items 1, 2 and 5 clean (24/24, 6/6, 24/24), MM-I's second killer added (1 -> 2 per denominator), **F-6.1** the LGM numeraire's half (inside a band measured against a *different* defect, and eq 11.1 never transcribed pointwise) and **F-6.2** T4's YoY `psi` (the FIXED leg's survives all 2323 tests; the two inflation-leg sites die only to another product's cross-check) - F-1.2's sibling site, the `tau=1` fixture again. Plus **F-6.3** Pyflakes never selected, **F-6.4**/**F-6.5** register, **F-6.6** the era selection written twice. **Remediated at T59** (v0.61.0, one tranche, the reaudit/05 precedent): F-6.1 0->21 killers, F-6.2's three sites 0->2 / 1->3 / 1->3 off ONE non-unit-`psi` fixture, MM-I 1->2 per denominator, `curves_for_era` single-homed at L1 (bit-identical), the T29 names narrowed, the table brought current, `F841` gated and 12 dead items removed, and **OI-6 closed - the ledger is empty again**. `docs/audit/reaudit_06_findings.md`. |

## Re-audit #2 — result (2026-11-10, v0.35.0, T1–T29)

A **clean bill**, cleaner than #1. Fired by the XVA arc close. Findings/rulings in
`docs/audit/reaudit_02_findings.md`.

- **Oracle power: CLEAN.** ~48 mutations, 0 holes; one proven-equivalent survivor. The signature-defect
  checks — did generalizing T25 into `credit_adjustment` (T27), extending T26's engine with collateral
  (T29), or the `is_historical` atom across five engines weaken an older oracle? — all held. F-1.2
  confirmed closed; the new `references` gate itself powered.
- **Duplication: CLEAN** (F-2.1 still one consumer short, correctly open).
- **Register accuracy: 1 LOW.** F-3.1 — the conventions-register "Immediate reading" summary was T24
  prose not updated under T26 (called C10 unguarded, counted five conventions). Rows were correct;
  summary **fixed in place**, no fix-tranche.
- **Charter staleness: CLEAN.**

## Re-audit #1 — result (2026-11-07, v0.27.0, T1–T22)

Two independent mutation passes (fresh contexts; mutants regenerated, not reused — Code's T15–T22
sweeps did not survive its session) plus the three tree-wide judgment passes. Findings and rulings in
`docs/audit/reaudit_01_findings.md`.

- **Oracle power — Jäckel arc (T15–T22): CLEAN.** 26 mutations, 0 holes; 2 proven-equivalent survivors.
- **Oracle power — inflation arc (T2–T14): 1 HOLE.** F-1.2 [MED] — the linker coupon `ψ` accrual
  survives a drop under all 818 tests (every fixture `ψ=1`, the §4 `τ=1` trap); production code
  correct, oracle degenerate; ~8.4% latent mispricing on a semi-annual linker. → **fix-tranche T23**
  (oracle hardening). *Found only because the sweep was extended past the first pass's domain — the
  §4 rule applied to the audit itself.*
- **Duplication & consistency:** 2 LOW (F-2.1 driftless-forward terminal inlined twice → rule-of-two,
  `to_go_deeper`; F-2.2 discount-from-forwards ×3 but different shapes → no action).
- **Register accuracy:** 1 MED + 1 LOW. F-3.1 — `conventions_register.md` C1–C6 describe the archived
  predecessor tree → **fix-tranche T24** (rebuild). F-3.2 — `to_go_deeper` stale lines → folded into T24.
- **Charter staleness: CLEAN.**

**Remediation: COMPLETE.** **T23** (v0.28.0) closed F-1.2 — the linker accrual oracle, test-only, the
drop-`ψ` mutant reproduced then killed. **T24** (v0.29.0) rebuilt the conventions register, corrected
`to_go_deeper`'s two stale lines and recorded F-2.1.

**T24 found a SECOND hole the audit had not, which is why the count above reads 2.** Re-deriving the
invariant-6 row meant mutating the valuation-date boundary in all five engines rather than reading
them: `>` → `>=` **survives** in three. Two of those three (`nominal_cap`, `yoy`) are **proved
equivalent mutants** — bit-identical prices across four schedules including the boundary, because a
Hull-White caplet whose expiry has passed is worth exactly zero. The third (`capfloor`) was a **real
41% mispricing** (5,929 → 8,364 on a schedule paying exactly on the valuation date), closed by
`test_INVARIANT_6_excludes_a_period_PAYING_EXACTLY_on_the_valuation_date`.

Worth recording for re-audit #2: the finding came from **re-deriving a register row by mutation
instead of by reading the code**. The register rebuild was scoped as a docs tranche; the hole was a
by-product of doing it honestly. Target 3 (register accuracy) and Target 1 (oracle power) are less
separable than the §9 list suggests.

**Next due (superseded — re-audit #2 ran at the T29 arc close; see its result above):** re-arms at
whichever of {next arc close, 11 tranches since **re-audit #2** at T29 ≈ **T40**} comes first.

---

## Re-audit #3 — equity & hybrids arc close (v0.44.0, T36b, 2026-11-13)

Fired by the **arc-close trigger** (the eleven-tranche cadence counter is at nine since re-audit #2 at
T29: T30, 31, 32, 33, 33b, 34, 35, 36a, 36b — so arc-close fires first, as at #2). Findings:
`docs/audit/reaudit_03_findings.md`.

- **Register-accuracy + charter-staleness passes (Cowork): clean.** One stale `to_go_deeper` header
  fixed (BROCKHAUS arc marked closed; the 13.1.2-for-the-stock route added); one overdue code-hygiene
  route re-flagged (the dividend-filter consolidation, `dividends_before(T)`, never done across the
  arc). `references.md`, `OPEN.md` (zero suppressions), the arc plan all current. No charter clause
  stale or in tension — the arc's lessons were ruled instances of existing clauses, so the charter
  covered new cases rather than growing.
- **Oracle-power mutation sweep (Code): DONE — 31 mutations, 30 killed, ONE survivor.** **F-3.1**: the
  T8 nominal bootstrap drops the accrual `ψ` and survives all 1430 tests — the `τ=1` degeneracy (every
  fixture ψ=1.0 on annual ACT/365F), **F-1.2's exact shape in a second, pre-Jäckel instrument**. The
  `src/` code is correct; the oracle is blind. **Ruled a real oracle-power hole → T37** (test-only:
  semi-annual fixture + `ψ≠1` premise, the T23 remedy; **plus a proactive τ=1 sweep of all
  accrual-bearing fixtures**, since the degeneracy has now bitten twice; plus a second killer for the
  thinnest single-point-of-failure oracle, the Sobol Gray code). The **oldest-first scoping was
  vindicated** — all eight T30–T36b mutations died; the only hole was pre-Jäckel. Re-audit #3 **logged
  complete**; the arc boundary opens once T37 lands.
- ~~**Oracle-power mutation sweep (Code): PENDING**, scope set~~ — full-tree, **oldest-first** (§9's
  binding emphasis; re-audit #1's only hole was in the oldest instrument), single-point-of-failure
  oracles flagged, the new L0 `Φ₂` and the equity closed forms swept for the first time. Survivors
  ruled by Cowork, appended to the findings doc.

**Addendum (T37 build, same day):** the proactive τ=1 sweep ordered above immediately found the
**third** instance — **F-3.2**, the T9 implied-vol surface dropping `ψ` (annual fixture, measured 9.00%→
5.80% vol understatement semi-annually). τ=1 has now bitten three pre-Jäckel instruments (F-1.2 linker,
F-3.1 bootstrap, F-3.2 vol surface) from one fixture convention. Ruled: fold F-3.2 into T37 (same class,
same remedy), make the sweep exhaustive (fix same-class survivors in-tranche, raise only different-class),
and — the T26b "gate a thrice-drifted discipline" precedent — **assess a mechanical guard** for the
all-unit-accrual fixture convention, building it in T37 if a clean mechanism exists. Four single-killer
oracles recorded (Gray code, MM-I denominator, YoY ψ, T26 Leg B); second killers added to the thinnest.
See `reaudit_03_findings.md`.

**CLOSED (T37, v0.44.1, 2026-11-14).** Remediation landed, test-only: F-3.1 and F-3.2 fixed (semi-annual
fixtures + `ψ≠1` premise, mutants die); the τ=1 sweep was exhaustive (every accrual multiplication in
`src/` mutated — no third same-class and no different-class survivor); the Gray-code second killer added
(a different method); MM-I/YoY recorded for re-audit #4. The **mechanical guard was assessed with two
built prototypes and declined** — τ=1 load-bearing-ness is a dynamic property no static gate can see
(7-of-14 false positives), so it stays the mutation sweep's job; charter §9 gained the gateability
boundary, guard → `to_go_deeper`. Re-audit #3 is complete; no `src/` defect was ever present (all holes
were blind oracles), no new debt, one charter edit (the §9 gateability boundary).

**Next due (superseded — re-audit #4 ran at the credit arc close; see below):** re-arms at whichever of
{next arc close, 11 tranches since **re-audit #4**} comes first.

---

## Re-audit #4 — the credit-derivatives arc close (v0.52.0, T44b, 2026-11-16) — COMPLETE (remediated T45: 5 blind oracles)

Fired by the **arc-close trigger** (the cadence counter sits at ten since re-audit #3 at T37; arc-close
fires first, as every time). Full scope and the two completed Cowork passes:
`docs/audit/reaudit_04_findings.md`.

- **(3) Register accuracy — DONE (Cowork).** Two stale `to_go_deeper` arc headers fixed in place: the
  `OKANE-2008` header ("T38–, in progress" → "T38–T44b CLOSED v0.52.0") and the **`CREPEY-2026` header**,
  stale ("T25–, in progress") since the XVA arc closed at re-audit #2 (T29) and **read past by re-audits
  #2 and #3**. `references.md`/`OPEN.md`/`conventions_register.md`/arc plan all clean (and the register's
  own id/citation integrity is now gated by `verify.py conventions`, T41c). A mechanical register-header
  gate is flagged as a candidate (statically decidable, thrice-adjacent) — not built, for a ruling.
- **(4) Charter staleness — DONE (Cowork): clean.** The arc's §4/§9/§3.5 additions describe reality;
  the deliberate non-additions (three dissolved questions, the vacuous-oracle restatement) left the
  charter leaner-relative-to-coverage, as at the equity capstone.
- **(1) Oracle power — PENDING (Code), scope set oldest-first.** FIRST named item: the proactive
  invariant-6 / historical-flow sweep (the tenth-shape escalation's first run — drop the filter on every
  module that has one, confirm a straddling fixture kills it; **verify, do not trust, the T43/T44a/T44b
  straddle claims**). Then the single-killer re-run table (below), the new L0/credit closed forms (first
  sweep — probe for the T43 scale-invariance and T39 reduction-anchor blind spots), then T1–T37.
- **(2) Duplication — PARTIAL.** The T44a tranche-composition duplication (flagged, likely resolved by
  `models/tranche_loss.py`'s one protocol + free functions — **Code verifies**, content until shown);
  `dividends_before(T)` still owed (no equity touch this arc); C2 still the widest OWED convention.

**Conduct rule for #4 (this arc's own lesson):** a surface's report that it did something is content, not
the artifact — Code re-derives each premise it reports; a sweep "no survivors" is evidence only of what
was swept.

### The single-killer re-run table (standing)

Headed "Accumulating for re-audit #4" until re-audit #6 found it two re-audits stale (F-6.4) - re-audit #5's record went to `docs/audit/reaudit_05_findings.md` instead, so the table §9 names as the standing re-run target had stopped holding the targets. Renamed to say what it is; the rows after T44b are owed and are the remediation's to add.

Single-killer oracles recorded as they are found, so the sweep has its re-run targets ready rather
than rediscovering them:

| from | mutant killed by exactly one test | note |
|---|---|---|
| re-audit #3 | MM-I's `τ/(1+τ)` denominators (`:154` real, `:155` nominal) | load-bearing; **second killer added at T59** (re-audit #6) — a per-leg *saturation requirement*, since the existing companion dropped **both** denominators and a one-leg drop landed on a third value. Each now dies to 2 |
| re-audit #3 | **T3's LINKER** first `ψ` | already-shipped hole (F-1.2); given a second killer at T37 — **re-measured at 2 at re-audit #6, T37 holds**. *(This row read "the YoY leg's" until re-audit #6: two different products' `ψ` were conflated, and the hardening credited here belongs to the linker. The YoY module's own sites are the row below.)* |
| re-audit #6 | **T4's YoY `ψ` — three sites, the fixed leg's at ZERO killers** | F-6.2, and not a single-killer note but a **surviving mutant**: `yoy_fixed_leg_value`'s `ψ` died to nothing in 2322 tests (+100.5% semi-annual, +301% quarterly, +1117% monthly), while both `yoy_inflation_leg_value` sites died only to T13's cross-product oracle **in another product's file**. One `τ=1` fixture (`VAL + 365·k` on ACT/365F) caused all three. Closed at T59 by one non-unit-`ψ` schedule: 0→2, 1→3, 1→3 |
| T82 | **`engine/trade.py:57`** — the trade SE's `abs(scale)` scaling | **HARDENED, not recorded — the row is retracted and kept only as the reasoning.** It was first logged as a single-killer because its only fixture was a ~7s `TimerOption`-under-Heston dispatch (the sole registry-dispatchable pair carrying an SE), so a second killer would have bought one test at the price of a `slow` exemption. That premise was **wrong**, and CI said so: the file read 7.31s locally and **16.0s / 17.9s on the two runners** — §9's own local-is-not-the-reading rule, missed a third time after T42 and T44a. Replacing the dispatch with a **registered known-estimate pricer** (the `test_engine_registry.py` pattern) took the file to **0.37s**, made the assertion exact rather than banded, and made hardening free: the scaling and the `abs` now die to **2** each, the second killer being the scale- and direction-invariance of `SE/|PV|` |
| re-audit #3 | **`risk/mc_exposure.py:259`** — tranche 26's Leg B numéraire divisor (`relatives.append(value / bond_end)`) | single **by design** — one leg, one identity; **re-measured at 1 at re-audit #9 and the row holds**, its killer being `tests/L5/test_mc_exposure.py::TestLegBTheMartingaleIdentity::test_the_numeraire_relative_swap_value_is_a_MARTINGALE_at_every_date`. **Pinned by PATH at #9 (F-9.6) after the prose identification misdirected the re-audit itself:** the row was first re-measured against `engine/swaption_mc.py:139`'s `annuity / numeraire_bond` — an unrelated division with 11 killers — and reported as "no longer single-by-design" before the identification was checked against `docs/tranches/26_mc_exposure_engine.md`. Exactly the conflation that hit the T3-linker/YoY rows at re-audit #6, live. Every row above is now pinned by path for the same reason |
| T38 | `CreditModel`'s recovery-range refusal | a guard with one behaviour; single killer is inherent |
| T38 | `CreditModel`'s shared-clock refusal | same shape |
| T39 | the leg's non-positive-horizon guard and the bootstrap's five refusals (arbitrage, its `>` boundary, maturity order, empty strip, recovery range) and the leg's horizon guard | six guards, one condition each — inherent |
| T40 | seven refusals across the forward CDS, the swaption and its model (forward start on/before the schedule, expiry on the schedule, positive strike, positive forward annuity, par-spread annuity, finite non-negative vol) | guards, one condition each — inherent. The three *load-bearing* single-killers (the direction factor, and `σ²` vs `σ²t` twice) were hardened in-tranche |
| T41 | three copula refusals (`|β| ≤ 1`, non-empty portfolio, shared clock) | guards, one condition each — inherent. The three load-bearing single-killers (the unit-β indicator twice, the name index) were hardened in-tranche |
| T42 | four basket refusals (two-name minimum, duplicate entities, mixed unit/sub-unit loadings, recovery range) and the missing-entity check | guards, one condition each — inherent. The three *load-bearing* survivors (notional scaling, the contract's entity list, the invariant-6 filter) were all **fixture gaps**, closed in-tranche |
| T43 | the LHP's recovery-range refusal, the tranche bounds' unit-interval refusal, the invariant-6 filter, the notional scaling, and the pool-entity mismatch | guards and scalings, one condition each. The three survivors shared a cause — **every oracle was relative**, so the tranche's *level* was unpinned while its shape was over-determined; closed with absolute-level oracles in-tranche |
| T44a | the pool-size minimum | one guard, one condition. Both survivors were about where an oracle **lives**: the width division was already fixed at T43 but only against the LHP model, and the step count survived because its own test **telescopes** (it reads the model's committed count). The tranche composition being duplicated across the two models is the reason the first was reachable — flagged for re-audit #4 |
| T44b | the empty-quote-set, positive-spread and unquoted-strike refusals | guards, one condition each — inherent. **No survivors.** The reachability refusal (the tranche's non-vacuous arbitrage oracle) was hardened 1→2: dropping it still *raises*, so only a test asserting the message is ours and names the reachable range discriminates |

| T45–T49 | the Gatheral arc's refusals — SVI's five parameter guards and the `b ≥ 0`/`σ > 0` bounds, the volatility swap's non-negative-variance and positive-maturity refusals, Bates' jump-intensity and grid guards | guards, one condition each — inherent. No load-bearing single killer survived re-audit #5's sweep |
| T50–T53 | the adaptive grid's decay threshold and `checked_call_price`'s three branches; the sweep instrument's own guards | the truncation branches are one condition each; `checked_call_price`'s **raise** arm was hardened 1→2 in-tranche (dropping it still raises, so the message discriminates) |
| T54–T55 | the bootstrap's one-equation-one-unknown refusal, the anchor and non-positive-factor guards; the swap's `annuity == 0` refusal | guards, one condition each — inherent. Re-audit #6 swept the load-bearing closed forms (20 mutations) with one survivor, F-6.1, which is not a single-killer but a **zero**-killer |
| T57–T58 | the LGM's non-negative-horizon and maturity-order refusals; the CSA threshold's finite/non-negative guards; the capstone's straddling-date and too-short refusals | guards, one condition each — inherent. **F-6.1** (eq 11.1's `½`) had **no** killer at all until T59's pointwise transcription took it to 21 |
| T60–T64 | **the whole commodity arc's closed forms** — the carry forward, both Asian double sums, the TW moment ratio, the spread cross term (including `rho -> rho^2`, the magnitude-only mutation), the Kirk weight, the Schwartz variance factor and forward decay | **zero single-killers**: measured at re-audit #7, every load-bearing target dies to **10-38** tests (lowest: T64's forward decay at 10; highest: T64's `1/(2k)` at 38). The two correlation instruments both bite independently -- `rho -> rho^2`, which preserves presence AND sign and changes only magnitude (T43's trap), dies to 18. Counts measured, not guessed |
| T66–T72 | **the short-rate arc's load-bearing targets** — Vasicek's variance integral, G2++'s `ρ` cross term in both variances, the multi-factor HJM drift sum, the CEV form's two printed defects and its three requirement-passing interior variants, the ncx2 primitive's Poisson weights and gamma branches, and the four caplet engines' invariant-6 guards | **zero single-killers** among them: measured at re-audit #8, 2–34 killers each (Vasicek's variance integral **34**; the ncx2 Poisson weight and downward recurrence **30** each; `cdf` from the upper gamma **29**; the gamma series stopping early **20**; G2++'s bond-variance `ρ` **19**; CEV's unsquared `z,w` **17**, printed defect (a) **15**, first-dof-doubled **13**, second-dof-shifted **12**, the deterministic shortcut **11**, `F→K` **10**, printed defect (b) **9**; the HJM drift sum **5**; G2++'s option-variance `ρ` and its `(α+β)` **4** each; `smile_caplet`'s invariant-6 filter **3**; `cev_caplet`'s **2**). **Three survivors, none a thin oracle:** **F-8.4** `VasicekParams.long_run_mean` at **0** — unused, untested surface (zero consumers in `src/` *or* `tests/`), §4's third survivor kind; **F-8.6** the ncx2 native survival at **0** — a real blind oracle, `pytest.approx(…, rel=…)`'s default `abs=1e-12` hiding a survival of exactly zero against a 1e-32 truth; **F-8.7** the Poisson break's `index > half` at **0** — a candidate equivalent mutant, proof owed. MM-I's two denominators re-measured at **2** each: T59's second killer holds. Counts measured, not guessed |
| T94 | the five remediation targets — `_market_of`'s market guard, the pillar curve-handle narrowing, `paired_mc_spot_greek`'s settled branch (and its boundary), both perturbation atoms, the single-homed `_prepare` unwrap | **applied 6/6, killed 6, survived 0**, and **four single-killers were hardened in-tranche rather than recorded** (the T38 precedent): `_market_of` 1 → **2** (a curve bump beside the spot bump, which also pins the per-caller wording), the narrowing 1 → **2** (the *projection* call site), `checked_shift`'s allow-zero contract 1 → **2** (a real call site's identity perturbation), and the settled branch 1 → **2** — but *not* the way it was first written. **The first attempt at that one failed and the count is why we know:** a book-level settled fixture was added on the assumption that `paired_book_mc_greek` routes through the single-trade entry point, and it does not (it reaches `per_path_payoffs` directly), so the mutation survived it and the count stayed at 1. The second killer that works takes the guard from the **other side of invariant 6's boundary** — one fixture expiring *on* the valuation date, one a year before — and a companion mutation narrowing `is_historical` to a strict `<` measures that the pair separates them: it dies to **1**, the boundary fixture alone, which is inherent (exactly one input distinguishes `>` from `>=`). The two already plural: `checked_step`'s reject-zero at **3**, the `_prepare` unwrap's `None`-is-zero branch at **5** — the latter the payoff of single-homing, since six copies had shared no coverage at all. Counts measured, not guessed — and one of them measured wrong first |
| T59 | `curves_for_era`'s two branches | 42 killers — the era lookup is read by every swap and capstone oracle, so single-sourcing it (F-6.6) made it the most heavily covered line in the arc |

*(The five rows above were owed since re-audit #4: the table was headed "Accumulating for re-audit #4"
and stopped at T44b while #5's record went to its own findings doc — F-6.4, added at T59.)*

T38's two load-bearing single killers were **hardened in-tranche** rather than recorded: the
protection-leg quadrature rule (1 → 3 killers, via a closed-form anchor) and the direction factor
(1 → 2, via a zero-spread sign asymmetry). The two that remain are refusal guards, where one
assertion is the whole behaviour — distinct from a numerical coefficient, which can be wrong by a
factor no single test pins.
