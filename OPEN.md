# OPEN — the debt ledger

Charter §8: no debt is silenced silently. Every suppression, shim, skip or load-bearing TODO is
here with a rationale and a re-open trigger, or it does not exist.

## Suppressions — the gated ledger

`verify.py debt` asserts **suppressions − entries = 0**, counting entries that begin `- [NG-`.
Nothing else in this file is counted, so a non-suppression item must not use that prefix.

**Currently zero.** No `# type: ignore`, `# noqa`, `# pragma: no cover` or `@pytest.mark.skip`
exists in `src/` or `tests/` (verified at v0.6.0).

**A removal trigger is a HYPOTHESIS, not a specification — profile before executing one, even a named
one.** A trigger is written when an exemption is *taken* — necessarily before profiling, since if the
cost were understood the fix would have been applied instead of exempted. So the named optimisation may
be the wrong one: **OI-8's** trigger addressed the ladder machinery, but 86% of the run was in the series
(T107 — a different fix, 8.98×, closed it); **OI-9's** trigger was correct yet could never have retired
the exemption by the arithmetic. Profile first; the trigger points where someone *guessed* the cost was,
and the profile says where it is. *(Ruled by Cowork 0552, from the T107/T108 findings; this preamble is
Cowork's.)*

## Other open items

### OI-12 · `tests/L4/test_vix_quadrature.py` is `slow-test-exempt` — OPEN (taken tranche 113, 2026-12-16)

**Taken because no lossless reduction remains without trading an oracle (Code's measurement, T113; ruled by
Cowork 0573).** The file reads **70–93%** of the 10s ceiling across six Windows readings — variance on an
*unchanged* file (the T113 70% is the bottom of that range, not an improvement), so at the ~1.3× runner
variance a reading can tip red. But both expensive quantities are already module-scoped (T74/T75), T107
took the incomplete-gamma recurrence **8.98×**, and the one remaining hot computation — the `HIGH_NC`
future behind **F-9.5's** second killer — is computed once. There is nothing left to reduce that does not
gut an oracle, and **§9 says an honest exemption beats a gamed green or a trimmed oracle.** So the file is
exempt from the `slow` ceiling, recorded here, `slow` passing without it for this file.

**Removal trigger — a PROFILED optimisation of the `HIGH_NC` path** (a cheaper ncx2/quadrature evaluation,
or a cheaper form of F-9.5's second-killer oracle), **not a guessed one** — the removal-trigger preamble
applies: a trigger is a hypothesis, so profile the file before executing it (OI-8 is the cautionary case —
its named trigger addressed the wrong 14% while 86% sat in the series). This is the **first** file to reach
the floor-and-at-variance-risk state; the relative ceiling (OI-11) stays deferred because exempting one
file is not yet whack-a-mole.


### OI-11 · the `slow` gate's Windows ceiling bunches — a WATCH, not an instrument change (opened tranche 110, 2026-12-12)

**Finding (T110, Code's dispatched CI runs, ruled by Cowork 0559).** `slow` is a fixed 10s per-file
ceiling on a `pytest <file>` subprocess, and on Windows CI the runner varies **~20% run-to-run**: two
dispatched runs of the *same code* read the top file at **8.7s / 87%** then **7.1s / 71%**. What is stable
is the **bunching** — ten files inside a ~1.3× band (54–71% of the ceiling), no outlier. So T108's red was
a symptom of a suite with little Windows headroom, not a single slow file, and `slow` will tip red there
periodically as files grow, whichever crosses first.

**Ruling (0559): carry it as a watch; no instrument change — on the grounds that nothing was at
variance-risk (71% × ~1.2 ≈ 85%, under the ceiling).** **That grounds is now FALSE by measurement, revised
0571 (T112).** The founding number was the *lowest* of a range the margin report has since filled out:
`test_vix_quadrature.py` (nothing to do with FX) read **87%** then **71%** (same code, T110 dispatched),
then **88%** (T111 `main`), then **93%** (T112 `main`) — a **71–93%** span across five readings of one
file, and `93% × 1.3 ≈ 112%` is past the ceiling, with `test_collateralised_capstone.py` right behind at
**91%**. The §8 "characterise severity by sweeping the domain, not one measurement" rule applied to this
entry's own founding number — exactly what the report did to it. **So the top files ARE at variance-risk; a
red is one bad runner-draw away, not a hypothesis.**

**Revised ruling (0571): apply the §9 remedy order NOW, do not wait for the red.** The margin report lets
us act on a *predictable* red, which is what "headroom is not bankable" is for. The order is unchanged —
**lossless reduction first** (the T110 pattern, CI-measured for real margin on both runners), on
`test_vix_quadrature.py` and `test_collateralised_capstone.py`; if a file is at its numerical floor with no
lossless reduction (T107 already optimised the VIX quadrature 8.98×, so this is live), take a ledgered
`slow-test-exempt` with a profiled trigger, **or** escalate to the **relative ceiling**. The relative
ceiling (per-file time ÷ a per-run speed proxy) removes the runner-variance confound at the root and is
§9-consistent (the paired-and-controlled principle on the gate itself) — but it is a §9 **instrument
change** with a real tradeoff (it catches a relative outlier but not suite-wide bloat, so it wants a
generous absolute cap beside it), so **its design is Bernardo's to confirm (§9)** when a reduction cannot
hold a top file under the ceiling with margin. **The margin report Code added** (the ten slowest with their
ceiling share, every run) is what makes this predictable rather than reactive. **Escalation condition
sharpened 0573:** the first floor-and-at-variance-risk file (`test_vix_quadrature.py`, OI-12) is handled by
a single `slow-test-exempt`, because exempting one file is not whack-a-mole; the relative ceiling earns its
build when a **second** file reaches that state (no lossless reduction left *and* reading above the ~78%
band), so exempting-each would be the pattern and the instrument change pays.

**Escalation trigger — PREDICTIVE, revised 0571.** The original trigger waited for an actual red ("a file
comfortably under the ceiling on a normal runner that tips red on a slow draw"). The margin report makes
that wait unnecessary: at the measured ~1.3× Windows variance, any file **reading above ~78% of the
ceiling** can tip red on the next bad draw, so a reading above that band is the signal to act — reduce the
file (the §9 order), do not wait for the red. The top two files (93%, 91%) have **already crossed it**, so
the trigger is tripped now and the remediation above is live. The **relative-ceiling** build earns its
place only if a lossless reduction cannot hold a top file under the ceiling with margin (the file is at its
numerical floor) — then it is Bernardo's §9 design call, not a new correctness ruling. A file genuinely
over budget always takes the ordinary §9 remedy regardless of this trigger.

**The SECOND file has now reached the band (0619, re-audit #14 remediation T123) — and OI-11's own order
says the relative ceiling is NOT yet triggered.** `tests/tooling/test_mutation_sweep.py` read 9.4 / 10.4 /
10.5 / 11.9 across near-identical content — flapping across the 10s Windows ceiling, the bunching this entry
names. A lossless reduction already applied (the review-guard fixtures build one repository and copy it by
filesystem, 11.9 → 9.4s, merged in T123) and it stands. But the relative-ceiling trigger requires a second
file with **no lossless reduction left** *and* above the band; this file is above the band (94%) yet a
lossless reduction **remains** — a split along a **real subject seam** (git-state / review-guard tests vs
mutation-scoring tests, matching the instrument's own `_counting` / `_signals` structure), which §9 allows
as lossless and is *not* the over-splitting-to-fit-a-clock §9 warns against. **Ruled (Cowork 0619): apply
the split — the §9 lossless-first remedy — as a small test/tooling unit; the relative ceiling stays
un-triggered because a lossless reduction remains.** OI-11's predictive trigger (above ~78% → act, do not
wait for the red) is what makes the split warranted now rather than churn against a passing gate. Code's
briefly-started OI-13 exemption was correctly **backed out** — an exemption for a gate that passes buys
nothing (§8); nothing of it is on `main`. The relative-ceiling instrument change remains Bernardo's §9
design call, earned only if the split cannot hold the file under the ceiling with margin (then it is at its
numerical floor with no lossless reduction left — the real trigger).

**POST-SPLIT MEASUREMENT (T124, Code) — the split held, and the gate still fails: a DIFFERENT file tips
red each run.** Three consecutive full-tier Windows runs on the same branch content:

| run | file that tipped red | reading | that file's other readings |
|---|---|---|---|
| `52559560701` | `tests/L0/test_bivariate_normal.py` | **11.0s · 110%** | absent from the top-10 of both prior runs (so <6.6s); **0.55s locally**, 105 tests, no numerical work |
| `52561299582` | `tests/L4/test_hw_bermudan.py` | **13.8s · 138%** | 8.1 / 8.3 / 9.4s |
| both | `tests/tooling/test_mutation_sweep.py` | **8.9 / 9.0s** | 9.4 / 10.4 / 10.5 / 11.9 before the split |

**What this establishes, and it is the thing this entry has been waiting for.** T124's split did what it was
specced to do — the instrument's file is now stable at 89-90% and no longer the one that tips — and the gate
**still cannot go green**, because the file that exceeds the ceiling is a *different, unrelated* one each
run. `test_bivariate_normal.py` is the clinching case: **0.55s locally against 11.0s on the runner** is a
**20× ratio** where every other file runs ~3×, and it did not reproduce on the next run at all. The gate is
therefore measuring **runner variance, not file cost**, and no per-file remedy can fix that — a split, a
memoisation or an exemption each move one file out of a lottery that then selects another.

So the relative-ceiling trigger is now **met on its own terms**: a file above the band with **no lossless
reduction left** is no longer the binding question, because the binding question is that *any* file in the
7-9s cluster can read 11-14s on a given run. **This is Bernardo's §9 design call** (OI-11's own framing), and
it is raised rather than worked around: **no exemption was taken** — one was begun at T123 for a passing gate
and correctly backed out (§8), and taking three now would be exempting the cluster rather than fixing the
measurement. Candidate formulations for that call, none of them Code's to choose: a **relative** ceiling (a
file's share of the run, so a slow runner scales every file together), a **best-of-N** reading on the one
step whose purpose is a timing threshold, or a ceiling raised to sit above the measured variance band with
the cluster's real costs re-profiled.
**RESOLVED (T125, v0.125.0) — and the relative ceiling was DECLINED on the measurement, not adopted.**
Bernardo ruled the relative ceiling (0620→); extracting the four runs' full top-10s to derive its
threshold **refuted its premise** before a line was written:

| | |
|---|---|
| per-run median of the top-10 | 6.80 / 7.15 / 7.75 / 7.10s — spread **1.14x** |
| most files, run to run | **1.08x - 1.24x** |
| `hw_bermudan` | 8.1 / 9.4 / 8.3 / **13.8** — 1.70x its own baseline |
| `bivariate_normal` | <6.2 … **11.0** (0.55s locally, 105 tests, no numerical work) |

The runner is **not** uniformly slow — the baseline cluster barely moves, so there is no run-wide
slowdown to normalise away. **One file stalls, transiently and independently**, which means the median
holds still while the stalling file's *ratio* spikes with its absolute time (1.38 / 1.45 / 1.42 / 1.94).
A relative ceiling would have had to sit above **1.94x median (~13.8s)** to pass the worst run — looser
than the absolute 10s it replaced — and would then have caught nothing. Implementing it would have been
a faithful implementation of a refuted design.

**Built instead: a breach is CONFIRMED by a second reading** (`verify.confirmed_over` +
`verify.readings_for`). A transient stall vanishes on the re-read; a genuinely slow file — the 60-70x
regression this gate exists for — breaches both. The **threshold is unchanged**, so this is not a
weakening: only confidence in the measurement improves. And it is **free on a green run**, because only a
breaching file is re-timed — asserted, not claimed (a passing file is timed exactly once).

It also gave the `slow` gate its **first oracle** (`tests/tooling/test_slow_gate.py`): the gate that
bounds every other file's cost had never been tested, which is the instrument-domain gap F-14.1 made
Cowork set a "fourth consolidates" trigger for. Sweep: **applied 7/7, killed 7, survived 0** — including
the re-introduced bug (the worse reading deciding, dead to 3) and the fix-silently-absent mutation (a
breach never re-timed, dead to 2). **This entry stays OPEN** only until a full tier confirms it on CI,
which is the reading that counts.

*(Not counted by `verify.py debt` — no `NG-` prefix, not a suppression. `workflow_dispatch` on the full
tier, also added at T110, is how a `slow`-targeted fix is CI-measured on its own branch; neither ruled tier
— PR or `main` — changed.)*

### OI-10 · `tests/L4/test_three_halves.py` is `slow-test-exempt` — **CLOSED** (taken tranche 101, closed tranche 105, 2026-12-10)

**Closed by lowering `_MAX_NONCENTRALITY` from `1e8` to `1e7`**, which was the ruled removal trigger
(0540). The file now runs **1.1s against the 10.0s ceiling** (was 3.1s locally and ~10.2s on the
Windows runner, a 2% margin), the exemption marker is gone, and `slow` passes without it.

**What the entry got wrong first, kept here because it is the lesson.** Its first draft proposed
`1e6` for a 10× cut and cited the constant's own note — *"far inside every band"* — as the
justification. That figure was measured **at 1e8**, not at the threshold being proposed, so it said
nothing about the one in question. The concentrated form's error is ≈ `4/nc`, so a threshold `T`
admits ≈ `4/T`, and `1e6` would have admitted `4e-6` where the tightest oracle's band is `1e-7`.

**The two conditions that actually decide a threshold** (and they are claims about *different*
oracles, which is why one number cannot answer both):

  (i) every oracle whose band is **tighter** than `4/T` must stay entirely on the series — its max
      noncentrality below `T` — so its band is never exposed to the concentrated error at all;
 (ii) every oracle that **does** reach `nc ≥ T` must tolerate `4/T`.

Measured: the `rel=1e-7` ladder-vs-transform anchor's three parametrisations top out at **2.22e6**, so
`T = 1e7` keeps it wholly on the series with a **4.5× margin** (i); the `rel=1e-5` logistic reduction
is the one that reaches the concentrated path, and `4e-7` sits 25× inside its band (ii). `3e6` bought
more speed on a 1.4× margin and was declined.

**The premise test is what makes it durable, and it is asserted to bite.** Condition (i) is a property
of those *fixtures' parameters*, not of a band — a later edit can push one past `T` and silently put a
`1e-7` oracle onto the concentrated form with nothing complaining. So the tranche asserts every
tight-band fixture's max noncentrality is below the threshold, **and** asserts that a drifted fixture
(case 2's `ε` from 0.3 to 0.1, which takes it to 2.0e7) breaches it — because a test comparing a
small property to a large constant can pass for being vacuous rather than for being true.

*(Verified at close: the tight oracle agrees at 4.19e-09, 6.80e-10 and 7.98e-08 against its 1e-7 band.
An earlier ad-hoc check of mine read these as outside the band; that was my own finite-difference
error — the wrong step and a spurious division — not the engine's. §4's "a reference is code too",
demonstrated on the closing measurement itself.)*

### OI-9 · `tests/L4/test_timer_option.py` is `slow-test-exempt` — OPEN (taken at tranche 79, 2026-11-24)

**The exemption.** The file carries `# slow-test-exempt:` with its reason. Measured **142.7s locally**
against the 10.0s ceiling — an order of magnitude over, not a marginal miss, and §9's "CI is the
measurement" means the runner figure will be worse again.

**Why it cannot be reduced to the ceiling.** The perpetual timer's price *is* a first-passage
expectation, and §6.2.2's closed form is deferred to the numerical track (ruled 0424: it needs a
complex-argument Bessel, a Bromwich density-inversion and a 2-D quadrature). So **both** non-MC pins —
the exact `ρ=0`/zero-carry Black–Scholes reduction and the §6.2.3 perturbation — are comparisons
*against* the simulation rather than substitutes for it. There is no closed form to price with until
§6.2.2 lands; the MC is the product.

**What was tried first, because an exemption is the last resort and not the first (§9).** Three
lossless passes, **222.1s → 175.3s → 142.7s**:

1. **oracle 1's three strikes share one simulation** — the first-passage law does not depend on the
   strike, so simulating per strike computed the same paths three times (one strike still goes through
   `timer_option_estimate`, so the production path stays pinned, not merely the payoff algebra);
2. **put-call parity's forward side read off the same paths** as its call and put rather than a third
   run — the paths are a deterministic function of the sampling, so they were identical anyway;
3. **the two `ρ` tests merged onto one module-scoped sweep** (OI-8's first move): the price question
   ("is the price `ρ`-blind?") and the joint-law question ("does `corr(ln S_τB, τ_B)` pin `ρ`?") are
   different questions about the **same** paths. Run at `σ_v = 0.4`, which *amplifies* `ρ`'s price
   effect and so makes the insensitivity claim harder rather than easier; and at 12k paths, where the
   correlation margin is still ~280 SE against the ~10 the claims need.

**What was declined, and why.** A **coarser step grid** was measured and refused: the single-seed bias
reading was **non-monotone** in step count (1.05, 1.43, 2.01, 0.21, 1.04 SE at 50/100/150/300/600
steps), which is sampling noise rather than a convergence curve — T21's rule is that a small effect
needs averaging over seeds, so no lossless step reduction is *establishable* from one seed, and
trading measured bias for clock would be §9's "timing gate shrinking an oracle". **Fewer paths** was
refused for the band-based oracles for the same reason in reverse: a larger SE *widens* every `k·SE`
band, which weakens resolution rather than preserving it. A **subject-seam split** (the clock's law
versus the option's value) was considered and declined because both halves would still exceed the
ceiling, so it would be §9's named over-splitting-to-fit-a-clock without avoiding the exemption.

**Removal trigger — EXECUTED at tranche 106, and it was not enough. The exemption STAYS, and the
arithmetic says it always would have.** Live-path compaction is done: the loop now carries only the
live subset, measured **74.2% dead width** before (2.42M path-steps needed against 9.41M paid) and
**3.42× faster** on the simulation after, against a 3.88× ideal. The *file* went **142.7s → 83.2s**
(1.72×, less than 3.42× because its remaining cost is spread across tests that do other work too),
and **the whole suite went 207s → 135s, a 35% cut**, since this file was ~70% of the `tests` job.

But 83.2s is still **8× over the 10.0s ceiling**, and that was arithmetically certain from the start:
even the ideal 3.88× applied to 142.7s lands at 37s. The trigger was named as the real optimisation to
do — which it was, and it is a genuine production speedup rather than a test trick — not as a thing
that would retire the exemption. Recorded plainly so the next reader does not re-derive the
disappointment: **the only route to removal is §6.2.2's closed form**, after which the MC becomes a
cross-check rather than the price.

**What the stream change exposed, which is worth more than the speed-up.** Compaction draws normals
per *live* path, so the random stream moved. Every correctness pin survived untouched — the
`ρ=0`/zero-carry Black–Scholes reduction, put-call parity, the exponential-martingale carry identity,
the `1/√N` SE convergence, the `σ_v²` hitting-time rate — which is what those oracles are for. One
test failed, and it was **passing on seed luck**: it took `abs(gap)` at a single seed over
`ε ∈ {0.05, 0.3, 0.6}` and required the three to sort. Measured across five seeds, that ordering holds
on **one of five**, because the gaps (0.03–0.24) sit *inside* the estimates' own standard errors
(~0.13). T21's rule precisely — a small effect needs averaging over seeds, and one sample manufactures
whichever answer it draws. Restated measurably: the **signed** bias (the perturbation *overprices*, and
the absolute value discarded the only systematic feature), **averaged over 8 seeds**, reading **0.5 SE**
at `ε=0.05` and **7.3 SE** at `ε=1.2`. And 8 seeds × 8k paths beat 5 × 20k on both axes — 17.1s against
26.0s, 7.3 SE against 8.9 — because what is averaged is the *bias*, so seed count is the lever and
per-seed paths are not.

### OI-8 · The two VIX test files were `slow-test-exempt` — **CLOSED** (taken tranche 76, closed tranche 108, 2026-12-11)

**Closed by the incomplete gamma's recurrence in `a` (T107), and confirmed where it had to be.** Both
markers are removed and the `slow` gate passed on **both CI runners** on `main` — which is the only
place that measurement exists, since the gate is skipped on the PR tier. The gate names any file it
finds over the ceiling, so a green with the markers gone is the per-file evidence.

Locally the two files went **2.97s → 1.29s** and **3.60s → 2.35s**; on the Windows runner they were
11.5s and 11.1s against the 10.0s ceiling, and the ~4× runner factor over the new local figures lands
both comfortably inside.

**The named trigger was the wrong optimisation, and profiling first is what caught that.** This entry
specified *a `noncentral_chisquare` mixture with per-argument early exit* — a vectorised survival that
drops arguments from the ladder as each converges. Measured, that would have won almost nothing:
**6,000 survival evaluations drove 141,585 gamma calls** (~24 ladder terms each) and **86% of the run
was inside the incomplete-gamma series**, not the ladder machinery the trigger would have shared.

What the profile pointed at instead: the ladder asks for `Q(a₀+j, x)` over **consecutive** `j` at a
**fixed** `x`, and the incomplete gammas satisfy `Q(a+1,x) = Q(a,x) + x^a e^{−x}/Γ(a+1)`. One series
evaluation plus an `exp`/`lgamma` per step replaces a series per step — **8.98× measured** on the VIX
future.

**Upward only, and that is a measured constraint.** Downward the recurrence subtracts and cancels
catastrophically: from index 40 at `x = 120` the relative error is **4.5e+22** — the value destroyed,
not degraded. Upward it holds to **2e-14** over 30 consecutive terms. The memoisation gets the safe
split for free: the walk goes outward from the Poisson mode, upward first, so upward steps find their
predecessor cached and recur while downward steps fall back to direct evaluation. ~55% of terms sit
above the mode, so the stable half is the larger half.

**The lesson worth keeping is about the entry, not the code.** A removal trigger written when an
exemption is taken is a *hypothesis* about where the cost is, formed without profiling — and this one
was wrong in a way that would have cost a whole tranche to discover by building it. **Profile before
executing a trigger, even a trigger this ledger itself named.** *(And the first implementation stepped
the recurrence in `log(x)` where the gamma's argument is the halved `x`; `tests/L0/test_noncentral_chisquare.py`
caught it in seconds with 0.0706 against 0.4082 — a wrong number, not a tolerance miss. A foundation
primitive carrying its own tests is what makes a failure name the primitive.)*

### OI-7 · `MarketSnapshot` carries a `# fields-exempt` marker — OPEN (taken at tranche 60, 2026-11-19)

**The exemption.** `market/snapshot.py`'s `MarketSnapshot` declares `# fields-exempt:` with its
reason in place. Tranche 60 added a `commodities` store — the commodity quote side, keyed by
`CommodityAsset` — which took the class from five fields to six.

**Why the marker rather than a bundle.** `verify.py fields`'s own docstring names the category: *"a
legitimately-wide aggregate / output-record / config type is allowed with an explicit
`# fields-exempt: <reason>` marker."* `MarketSnapshot` is the tree's one aggregate — a clock, the
term structures, and **one quote store per keying dimension** (inflation prints by index, equity
quotes and skews by ticker, commodity quotes by symbol). Nothing in it is a loose primitive wanting
grouping, which is the smell §7's limit exists to catch; and the §6 precedent set by `survivals` and
`projections` is that a different keying dimension gets its own store rather than a `None` hung on an
existing one. So this is not §7's "un-bundled vocabulary" case, and raising the limit was never on
the table.

**What the alternative would cost, measured rather than asserted.** Bundling the four quote stores
(`fixings`, `equities`, `equity_skews`, `commodities`) behind one `quotes` value object takes the
class to three fields with room for the whole arc. It would read `market.quotes.equities` at **11
sites in `src/`** and change **26 construction sites across 12 test files**. That is affordable — but
it changes the **durable public contract** §0 names as in scope for this library, which is a design
ruling, and tranche 60 was specced as the arc's lightest tranche.

**Severity: none numerically.** No number moves either way; this is about where a boundary is drawn.
The risk the marker carries is that a seventh and eighth store accrete behind it unexamined, which is
exactly why it is ledgered rather than left silent.

**Ruled by Cowork, 2026-11-19 (the T60 review): the exemption STANDS, and the bundle is DEFERRED
rather than declined.** `MarketSnapshot` is the tree's one true aggregate and every field is already
a value object, so this is the gate's sanctioned category and not the loose-primitive smell §7's
limit exists to catch. The deciding argument against bundling *now* is that reshaping the **durable
public contract** (§0, explicitly in scope for this library) under field-count pressure from a
commodity-forward tranche is backwards: the bundle should be a deliberate contract decision, not a
side effect of a gate firing in an unrelated arc.

**Re-open trigger:** **the next market-data arc that adds a keying dimension to `MarketSnapshot`.**
FX is the likely one. The bundle becomes the right shape when the aggregate grows again, and the
field pressure is then its forcing function rather than its cause — §6's decide-at-the-next-consumer
discipline, applied to the aggregate: three keyed stores today, one more and we bundle.

The marker should stay **rare** — aggregate, output-record or config types only. It is the first in
`src/`, and that is the bar it sets.

### OI-6 · `nominal_bootstrap._validate` admits a quote set that skips a pillar, then crashes — CLOSED (fixed at v0.61.0, tranche 59)

**The defect.** `market/nominal_bootstrap.py`'s `_validate` checks that each par-swap quote's
schedule *extends* the previous one (a prefix match on the payment dates). That admits a set which
**skips** a pillar — a 3y schedule does extend a 1y one — and such a set leaves **two** unknown
discount factors in a single par condition. The bootstrap then reaches for the pillar that was never
solved and dies with a bare

    KeyError: datetime.date(2028, 1, 1)

**Severity: low, and the bound is the point.** It crashes on malformed input; it ships no wrong
number. A quote set that skips a pillar is underdetermined, so there is no right answer being
computed badly — the only defect is that a **precondition surfaces as a crash instead of a
refusal**, which §3.4 is explicit about ("failure is a value — never raise-and-hope"). Every quote
set in the tree's own tests and fixtures is pillar-by-pillar, so nothing in the library is affected.

**How it surfaced, which is the familiar shape.** Tranche 54's projection bootstrap needed the same
precondition and stated it directly — **one equation, one unknown**: a par quote determines exactly
one new pillar, so a set must step one at a time — and refuses in domain vocabulary naming the
unsolved pillars. Writing the new thing correctly is what exposed the old roughness, the same way
tranche 49's adaptive-grid work surfaced OI-4. T54 did **not** reach into tranche 8's module: one
unit per tranche, and this is tranche 8's.

**The fix** is the one-line condition T54 already carries, plus its test: count the pillars a quote
introduces and refuse unless it is exactly one. It belongs in `_validate` beside the prefix check,
whose intent it completes.

**Re-open trigger:** the next tranche that touches `market/nominal_bootstrap.py`, or re-audit #6 —
whichever comes first.

**Closed at tranche 59**, by the re-audit #6 remediation, on the second of those triggers. The fix is
the one this entry prescribed: `_validate` counts the pillars a quote introduces — the payment dates
not already solved — and refuses unless it is exactly one, in domain vocabulary naming the unsolved
dates. A `ValueError` beside the prefix check, matching every other guard in `_validate` and T54's
identical refusal; **not** a `PricingFailure`, which is §3's *engine* return and would change an L1
curve constructor's type for every caller. *(The T59 spec's one-line shorthand said `PricingFailure`;
Code built to this entry's own prescription and raised the discrepancy rather than settling it — §10.)*

Two killers, not one: dropping the guard still **raises** (the original `KeyError`), so only a test
asserting the message is *ours* and names the unsolved dates discriminates — the T44b reachability
shape. A third test asserts a pillar-by-pillar set still bootstraps, so the guard is not vacuous.

One pre-existing fixture moved: `test_quotes_out_of_MATURITY_ORDER_are_refused` used `[3y, 1y, 2y]`,
whose **first** quote introduces three unknown pillars at once — legitimately caught by the new guard,
but for the wrong reason. It now walks `1y → 2y → 1y`, which isolates the ascending-maturity rule with
every quote legal under the pillar guard.

### OI-5 · `tests/L4/test_oi4_adaptive_truncation.py` was `slow-test-exempt` — CLOSED (removed at v0.56.1, tranche 53)

**The exemption.** The file declares `# slow-test-exempt:` with its reason in place. It establishes
the **no-arbitrage requirement over OI-4's mapped region** — twelve `(σ_v, T)` cells, four strikes
each — and every price there is a Fourier inversion at an extended grid (up to 32,001 nodes, two
characteristic-function evaluations per node). Measured **2.8s locally, ~11s on the Windows CI
runner** against the 10.0s ceiling.

**Why the exemption rather than a trim.** The region *is* the oracle's domain. §4's floor rule is
that an oracle must contain the failure, and this region is what caught a defect that had shipped
for sixteen tranches; cutting cells to fit a stopwatch trades the thing that works for the thing
that measures it. The work was already reduced as far as it goes without that trade: memoising the
pricer (lossless — the pricer is pure, §3.1), merging two redundant sweeps into one (prices that
fall with the strike and are non-negative at the highest strike are non-negative throughout), halving
the high-precision reference grid to twice the widest range the fix selects, and splitting the
arithmetic-floor oracles into their own file along a real subject seam. That took it from 5.9s to
2.8s and no further.

**The real fix, which is why this is debt and not a standing exemption.**
`gil_pelaez_probabilities` re-evaluates `φ(u)` at every node **for each strike**, although `φ` does
not depend on the strike — only the `exp(-iuk)` phase does. A smile therefore costs 4-10x what it
needs to, in production as well as in this file. Sharing one `φ` evaluation across the strikes of a
given model and maturity would bring this file comfortably back under the budget *and* make real
smile pricing several times faster. It was **out of tranche 50's scope by ruling** ("No reshaping of
the inversion where it was already correct" — the waste is not incorrect, just wasteful), so it is
raised rather than folded in.

**Resolution (tranche 53, `v0.56.1`).** The named trigger fired as intended: `φ(u)` is now evaluated
**once per `(model, maturity)`** rather than once per strike, so the region sweep's cells price their
whole strike ladder on one `φ` sweep. **The exemption marker is removed and the gate protects the
file again.**

**The measurement, since the closure was explicitly conditional on it (§9 — CI is the reading, not a
local stopwatch).** The marker was taken off *before* pushing, so the gate actually measured the file
rather than skipping it, and both runners pass: **ubuntu 3m49s, windows 6m55s**, with `slow` green.
Locally the file went **2.8s → 2.13s** wall (its test work 2.54s → 1.62s).

**And the honest note on the size of the win here.** OI-5's entry predicted 4–10×; the file improved
by ~25%, because its cost was never dominated by the region sweep alone — the high-precision
reference grid (64,001 nodes, 16× the committed one) is the dearest thing in it, and the SVJ sweep
next. Batching all three is what cleared the ceiling. The 4–10× figure is the saving on **one
maturity's `φ` evaluations**, which is what a smile-pricing caller sees; it was never the whole
file's runtime, and the ledger entry should have said so.

**What the fix is not.** No production *product* prices a smile today — `price(product, model)`
prices one option per call — so the saving is realised by the four test files that sweep or fit a
smile at one maturity, and prospectively by any smile consumer. The waste was in `src/` and the fix
is in `src/`; claiming a realised production speedup would be the prospective claim §6 refuses.

### OI-4 · The Heston/SVJ Fourier grid returned a NEGATIVE call price in the far short-dated wing — CLOSED (fixed at v0.55.1, tranche 50)

**The defect.** `engine/heston_fourier.py`'s committed inversion grid (`upper=200`) does not resolve
the deep out-of-the-money, short-dated corner at high vol-of-vol. Measured at
`HestonParams(kappa=2.5, theta=0.06, sigma_v=0.9, rho=-0.3, v0=0.02)`, 30 days, `K = 130` on a spot
of 100:

| grid | price |
|---|---|
| committed `upper=200, count=4001` | **−2.499781e-04** |
| reference `upper=1200, count=24001` | **+1.747280e-05** |

A **negative call price** — an arbitrage violation, not merely an inaccurate one — wrong by 2.7e-04
absolute. It has been on `main` since tranche 33, sixteen tranches.

**Why no oracle saw it.** This is §4's *"a reference is code too"* shape (T20a, T25) in its sharpest
form: tranche 33's oracles checked the engine against *the same kind of grid the engine uses*, so in
the one regime where that grid is wrong, the reference was wrong with it. Nothing in the suite priced
a deep-OTM short-dated option at high vol-of-vol against a high-precision reference. It is the same
defect **tranche 49 fixed one regime over** — SVJ's jump tails make `φ` decay even more slowly, which
is why `engine/bates_fourier.py` commits `upper=400` and oracles that constant's value; chasing that
measurement backwards is what surfaced this.

**Interim handling, and what was deliberately NOT done.** `tests/L4/test_fourier_inversion.py`'s
regression set is 54 of 60 points: the six that fall below `1e-3` absolute (quadrature residue rather
than prices, this one among them) are **excluded with the reason asserted in the test**, not pinned.
Pinning would have regression-locked a wrong number, which §8 forbids — debt may never buy a green
oracle. The exclusion is itself guarded by `test_THE_EXCLUDED_REGIME_is_named_and_still_fails`, which
asserts the committed grid *does* disagree with a fine one there, so the exclusion cannot quietly
become a hole.

**The fix** is a remediation tranche out of **re-audit #5** (the T45-from-re-audit-#4 precedent), not
a patch bolted onto the arc close: an adaptive or regime-aware truncation for the Gil-Pelaez
inversion, oracled against a high-precision reference *in the regime the present grid cannot
resolve*. A fixed wider constant is not obviously right either — it would cost every pricing call to
fix a corner — so the shape of the fix is part of the tranche, not assumed here.

**Resolution (tranche 50, `v0.55.1`).** Fixed by an **adaptive truncation** keyed to the integrand's
measured decay, `engine/fourier_inversion.adaptive_grid` — not a wider constant, which would have
taxed every pricing call to repair a corner. The range doubles from tranche 33's `upper = 200` until
`|φ(u)|/u` falls below `1e-13`, at fixed node spacing so only the truncation error moves; everywhere
the old bound already sufficed the search stops at once, so the benign path selects the same grid and
returns the same numbers.

**And the severity sweep found a second thing the ledger did not predict:** truncation error falls
under refinement only until it reaches an *arithmetic* floor and then stalls. `P1 = ½ + I/π` cancels
two `O(½)` quantities, so it carries an absolute noise floor of ~2e-13 whatever the grid, and a price
inherits `forward × 2e-13`. So `checked_call_price` reads a raw inversion output in three branches: a
price above the floor; `0.0` within it (zero is the honest rendering of a number smaller than the
arithmetic that produced it); and a **refusal** below it, because a materially negative call price
means the method failed rather than that the option is cheap. The refusal is what keeps the zero
honest — a bare clamp would have turned this very defect into a clean-looking `0.0`, and seven orders
separate the two.

Over a 600-point `(σ_v, T, K/F)` sweep: **113 materially negative prices on the shipped grid, zero on
the fixed one.** The mapped region reprices to a high-precision reference at 1e-6 relative or better.
Mutation: applied 17/17, killed 17, survived 0 — after two gaps the sweep found and the oracles did
not (the rule could walk to its 25,600 cap with every price still correct, and the SVJ engine never
reached the floor rule at all).

**The six excluded regression points stay excluded**, and deliberately: their bit patterns were
captured on the broken grid, so restoring them would pin the wrong numbers (§8). The regime's
correctness now lives in `tests/L4/test_oi4_adaptive_truncation.py`;
`tests/L4/test_fourier_inversion.py`'s guard records the repair rather than the defect.

**What remains, stated rather than closed silently:** prices below `forward × 1e-12` are returned as
zero because the Gil-Pelaez form cannot resolve them — a limit of the *parameterisation*, not of the
grid. A formulation that integrates the option value directly (Carr–Madan, or a COS expansion) would
not cancel that way; that is a new object, not a fix, and is recorded in `docs/to_go_deeper.md`.

### OI-3 · `norm_cdf` lower-tail cancellation — CLOSED (fixed at v0.25.0, tranche 20c)

`foundation/distributions.py`'s `norm_cdf` computes `Phi(x) = (1 + erf(x/√2))/2`, which cancels
catastrophically in the lower tail (`erf → −1`): at `x = −7.03` its *relative* error is **6.1e-06**
against an independent high-precision CDF, versus **7.4e-15** for `erfc(−x/√2)/2` — nine orders of
magnitude. Green for fifteen tranches because its oracle asserted an **absolute** "tails → 0/1" bound,
blind to relative error where the value is ~0 (§4).

**Not patched inline, because it is not bit-identical and nineteen tranches of oracles read it.** The
robust single form is `0.5·erfc(−x/√2)`, provably the same quantity (`erfc(−y) ≡ 1 + erf(y)` in ℝ), so
the fix is the §4 pure-refactor: the identity where the forms agree (centre, to ULP — existing oracles
stay green) plus a **relative-accuracy oracle across the full range** it has never had, cross-checked
against `scipy.special.ndtri`/`ndtr`. T20a worked around it (used the `erfc` form in the Acklam
refinement) and added a second `erfc`-based CDF alongside; that duplication is retired when `norm_cdf`
itself moves.

**What the gap costs today:** little for the existing pricers — option `N(d)` weights need *absolute*
tail accuracy (a deep-OTM probability ≈ 0 contributes ≈ 0 to the price), which the `erf` form has. The
relative error bites only where a small tail probability is itself the answer — the inverse-CDF
refinement, already worked around. So nothing ships wrong today; the defect is latent.

**Resolution (2026-11-07, v0.25.0 — tranche 20c).** `norm_cdf` is now `0.5·erfc(−x/√2)`. The T20a
`erfc` sibling is **retired**: it existed only because `norm_cdf` could not be trusted in the tail, so
fixing the cause removed the workaround rather than leaving both (§6). The relative-accuracy oracle it
never had is in place — below 1e-13 across `[−9, 9]`, with the superseded form asserted to **fail** it.

**The defect was worse than OI-3 recorded.** This item said 6.1e-06 relative error at `x = −7.03`;
pre-registering the oracle showed the worst case over `[−9, 9]` is **1.0** — a 100% relative error,
because below about `x = −8.3` the old form returns **exactly 0.0**. Not an inaccurate probability but
a lost one.

**Purity, as a measured partition rather than one tolerance** (§4 — a flat "a few ULP" claim would have
been false): `x ≥ 0` agrees to **1 ULP** (bit-identical at 88% of a fine grid, both forms accurate to
~2e-16); down to `x = −4`, tens of ULP; below `x ≈ −5` the forms diverge and the divergence is the
**old** form's error, attributed by comparing both against `scipy.special.ndtr` rather than merely
noted. The whole suite stayed green unchanged at 760 tests — corroboration, not the proof.

A side finding: beyond `x ≈ −37` our form resolves **further than the reference** (at `x = −38` scipy's
`ndtr` underflows to exactly 0.0 while `erfc` still returns a subnormal), so the deep-tail oracle's
bound reflects the reference's accuracy, not ours. **Closed.**

### OI-2 · §3 invariant 7 — CLOSED (accepted by Bernardo, implemented at v0.20.1)

Charter §3 gained invariant 7 at v0.20.0 (Cowork's T17 ruling): *"a `PricingResult` from a
Monte-Carlo pricer carries its **standard error**"*. **No pricer does this yet.** `PricingResult` has
`pv`, `accrued` and `basis`; `engine/swaption_mc.py` computes a standard error inside `estimate(...)`
and discards it.

**Ledgered rather than implemented, and the reason is whose call it is.** Cowork ruled it and
explicitly deferred the code (*"when you land it, the caplet and swaption pricers set it"*), while
flagging that **Bernardo owns §3 and may veto**. Landing a change to the engine contract before that
veto window has opened would pre-empt the person who owns the section. But §9 is equally explicit
that a charter stating a practice the repo does not follow is worse than one that is silent — the
error §8 and §9 both had to correct — so the gap is recorded here instead of left to be discovered.

**What the gap costs today:** every banded oracle over an MC pricer re-simulates to recover the SE
(`tests/L4/test_swaption_mc.py::_estimate_from_paths`). That is one extra simulation per banded case
and, as the ruling notes, a *correctness* smell rather than only an efficiency one — a re-simulated
SE describes different paths than the price it bands. It is not currently wrong, because the helper
re-simulates with the **same seed, grid and config**, so the paths are identical by construction; the
oracle asserts exactly that by pinning the engine's own PV to `mean × discount × notional` at
`rel=1e-12`. So the band does describe its own price. The smell is that nothing structural keeps it
that way.

**Resolution (2026-11-05, v0.20.1).** Bernardo **accepted** invariant 7, which was this item's
re-open trigger. `PricingResult` gained `standard_error: float | None = None`;
`price_european_swaption` sets it, scaled by the same deterministic `discount x notional` as the PV;
the banded oracles now read `out.standard_error` instead of re-simulating. Exact pricers inherit
`None` from the default and were not touched, so no other engine changed.

**One part of Cowork's build note did not apply.** It said *"the caplet and swaption pricers set
it"*; `mc_caplet_price` returns a `MonteCarloEstimate`, not a `PricingResult`, and that type has
carried `mean`, `standard_error` and `n_samples` since tranche 15 — its docstring already states
invariant 7's principle (*"an MC engine that returned only a price would make every downstream oracle
invent a tolerance"*). So the caplet pricer already honoured the invariant by a different route and
needed no change. Converting it to return a `PricingResult` would be a design decision nobody ruled,
so it was not done.

`_estimate_from_paths` survives in the oracle with a narrower and better purpose: an independent
recomputation of the payoff on the same paths, pinning the engine's mean *and* its error bar, rather
than supplying a number the engine could have been wrong about. **Closed.**

### OI-1 · §8's crosscheck markers — CLOSED (spelling fixed; discipline was working, six of six)
**Opened:** 2026-11-01 (T1–T6 checkpoint). **Ruled closed** by Cowork the same day on the premise
that the markers had zero instances. **REOPENED by Code, 2026-11-01, because that premise is false
and it was Code's own error.**

**There are SIX markers, covering the model-dependent pricers and the inflation curve:**

```
models/jarrow_yildirim.py:44    quantlib YoYInflationSwap / JY convexity
market/inflation_curve.py:15    quantlib ZeroCouponInflationTermStructure
engine/yoy.py:24                quantlib YoYInflationSwap
engine/inflation.py:16          quantlib ZeroCouponInflationSwap
engine/inflation.py:101         quantlib CPIBond
engine/capfloor.py:20           quantlib YoYInflationCapFloor
```

**Why it read as zero.** The charter specifies the marker as `# crosscheck: …` — a *comment*. The
practice writes `crosscheck: …` as a line in the module's **provenance header docstring**, with no
`#`. Code grepped the charter's literal spelling, got nothing, and reported the mechanism empty.

**This is charter §4's own defect class, committed by the person who had just invoked it: the
search's domain excluded the form the thing actually takes.** The discipline was never dead — it
is at six of six model-dependent sites, which is what "complete by construction" was asking for.

**What is actually open, and it is small:** the charter says `# crosscheck:` and the tree says
`crosscheck:` in the provenance header. One of the two spellings is wrong. The header form is
arguably the better one — it sits with `stock:`/`source:`/`oracle:`/`slice:`, which is where a
reader looks for provenance — in which case §8 should say so, and a gate becomes trivial (the
`provenance` gate already parses those headers).

**Not ruled here.** Cowork's narrowing (on disk, **not committed**) argued "an ungated prose rule
reached zero instances across six tranches — gate a discipline or do not legislate it." The
conclusion may still be right, but **that rationale does not hold**: the rule reached six of six.
A second claim in the narrowed clause also does not hold yet — it says the sites are "enumerated in
`docs/papers/coverage-berhan-2012.md`", and that document has no cross-check column at all.

**RE-RULED and CLOSED (Cowork, 2026-11-01), on the corrected facts.** The narrowing is **retracted**
— its rationale ("an ungated rule reached zero") was false (six of six) and its second claim (sites
"enumerated in the coverage map") named a cross-check column that does not exist; both were my own
unverified assertions, the same §4 defect (a domain excluding the form the thing takes) that made
Code's grep miss the markers. The discipline was working. **Ruling:** keep it; fix only the
spelling. §8 adopts the **provenance-header `crosscheck:` form** (no `#`) the tree already uses — it
belongs with `stock:`/`source:`/`oracle:`/`slice:`, and the `provenance` gate already parses that
header, so validating the `crosscheck:` line's *form* is a cheap gate extension (small, non-blocking,
owed to the provenance gate). **Presence** stays a review/checkpoint check — it is six of six now —
until drift ever argues for a presence gate. Charter §8 edited to match. **Closed.**
**Blocks nothing.**

---

_History (the original finding, kept because it was wrong and the wrongness is the lesson):_

Charter §8 requires a `# crosscheck: <library> <thing> — deferred …` marker "at every site that
wants a known-library cross-check, so the optional QuantLib tier is complete by construction, not
from memory." `grep -rn '# crosscheck:' src/` returns **nothing** across T1–T6 — so the mechanism
that is supposed to make the QuantLib tier complete by construction is currently empty, and the
tier would have to be assembled from memory, which is the exact thing the clause forbids.

`docs/checkpoints/CP_inflation_vertical.md` §4 originally asserted the markers were "placed at
every site that wants it". They are not; the claim is corrected in that document.

**Not silently fixed, because the choice is not mine.** Either the clause is enforced — and then
markers are owed at every JY and cap/floor site across five tranches, which is a tranche of work
and wants a gate (`verify.py crosscheck`) or it will drift again — or the clause overreached for a
library this young and should be narrowed to "the QuantLib tier names its own sites when it is
built."

**Re-open trigger:** when the QuantLib cross-check tier is actually scheduled, or at the next
checkpoint, whichever comes first. **Blocks nothing** — every tranche's own oracles are green and
the QuantLib tier is explicitly outside the reproducibility contract and every merge gate.
