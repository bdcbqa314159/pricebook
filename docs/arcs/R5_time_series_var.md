# R5 — time-series / VaR · the statistical-oracle tier · the LAST structural column

> **STATUS: RATIFIED — Bernardo assented 2026-12-30 (T126).** The track pick (repeat structural → R5) is
> the re-audit's (4) pass, and **opening R5 was also a §4 ruling** — the statistical-oracle tier
> `out_of_method` had held open since the XVA spine arc, and that extension was Bernardo's and Cowork's to
> rule jointly (`out_of_method.md`: "building one is itself a ruling, not a tranche"). It is now **§4's
> statistical-oracle-tier clause in `CLAUDE.md`**, in Cowork's drafted wording, unchanged.
>
> **R5 is open and buildable.** Note what the ratification does and does not settle: the tier exists, three
> named kinds sit *below* the existing four, and **R5.1 needs none of them** — parametric VaR/ES is a closed
> form, so the first tranche is anchored the ordinary way and the tier is not exercised until a tranche
> actually reaches for it. The **backtesting source question is deliberately still open** (no held text
> covers Kupiec/Christoffersen; the likely answer is ruling the POF statistic foundation-level and derivable
> — the binomial likelihood ratio — which is its own §4/§5 call). It bites at **R5.2**, not before, and
> Bernardo deferred it rather than bundling it.

## What R5 is

The one risk dimension R1–R4 cannot express. R1 represents a position, R2 risks it by greeks, R3 by
scenario/P&L, R4 over its life — but all of those are **one repricing** (or a deterministic sequence of
them). R5 is a **distribution over many repricings**: historical and simulated VaR, expected shortfall, the
P&L distribution of a book over a horizon, validated by **backtesting**. This is the risk a desk reports to
its risk committee, and the 1.0 purpose names it ("…and **risk** a position"). It is the last structural
column on the `STATUS.md` 1.0 scorecard.

It is *structural*, not literature: the oracle is the existing verified catalogue (a book repriced under a
shocked snapshot is R3's machinery; the distribution is many of those), extended by the statistical tier
below. FX was the literature test that the representation is currency-general; R5 is the test that the
representation is **distribution-general** — that "value a book under a market" composes into "value a book
under a thousand markets drawn from a model or a history."

## Why opening R5 forces a §4 ruling — and why it is the GENTLEST possible first instance

A VaR number is not a closed form; it is a quantile of a simulated P&L distribution. Taken naively that is
exactly what the oracle gate refuses — "runs and looks right," a number validated by a second stochastic run
or a backtest plot, the Crépey-neural-net shape that sits in `out_of_method`. So R5 cannot be built under §4
*as it stands*.

**But VaR is far better anchored than the neural-net XVA that first opened the `out_of_method` bin — which
is the argument for opening the tier *here*, at its gentlest instance, rather than at the deep end.** Three
of the method's existing tools reach most of R5 with **no extension at all**:

1. **Closed-form reductions exist.** Parametric (Gaussian) VaR is a closed form:
   `VaR_α = −(μ + σ·Φ⁻¹(1−α))` on a normal P&L, and expected shortfall likewise
   `ES_α = μ + σ·φ(Φ⁻¹(α))/(1−α)` — both transcribable, both reducible. A historical or Monte-Carlo VaR
   **reduces exactly to the parametric one in the Gaussian limit**, so it is anchored by the T66
   reduction-with-a-rate: exact at the limit, an O(1/√N) convergence rate approaching it, the companion
   exercising a non-Gaussian regime the reduction is blind to (the T39 companion rule — a heavy-tailed draw
   the Gaussian limit cannot see). `Φ⁻¹` is already built and oracled (`ACKLAM-2000`, T20a); the ES
   functional is the Bachelier-positive-part shape already in `credit_valuation_adjustment.py`.
2. **Backtesting is a REQUIREMENT oracle with a KNOWN null distribution, not a plot.** The Kupiec POF
   (proportion-of-failures) test and the Christoffersen independence/conditional-coverage test have exact
   null distributions (`χ²` with known dof) — so "the 99% VaR is exceeded on ~1% of days, exceptions
   independent" is a *requirement derived from the finance*, pinned by a test whose rejection region is a
   closed form. That is a §4 requirement oracle (survives a transcription error), not "no number off a
   plot." Backtesting enters the method as a falsifiability **requirement**, exactly as `out_of_method`
   hoped ("a falsifiability test").
3. **Variance reduction / importance sampling for the tail is oracle-able by the EXISTING discipline** —
   unbiasedness proved before any variance credit (the T19 rule: a control centred on an approximation
   injects permanent bias; the free controls live in the measure), the variance ratio measured not plotted
   (T21), the rare-event/importance-sampling estimator (`KROESE` ch 10) anchored by unbiasedness + the rate.

**So the genuine §4 extension R5 needs is narrow:** a named green oracle for the one case where *no* closed
form, cross-check, or requirement-identity reaches — a simulated risk number in a non-Gaussian, non-reducible
regime, accepted via a **twin-MC convergence band with its resolution asserted** (the T17 banded-resolution
rule — a green is evidence only about the defect size the band resolves) and the simulation treated as a
**procedure oracled step-wise** (the T18 rule — a price/quantile bound cannot see the algorithm that produced
it, so oracle the draw, the shock application, the reprice, the order statistic pointwise). The tier accepts
convergence-based validation as a named oracle **only after** the reduction, the requirement, and the
coverage test have each been exhausted — it is the fourth preference, below "trusted mark," never a
substitute for a reduction that exists.

### The §4 clause, as ratified and now in `CLAUDE.md` (drafted here; wording unchanged)

> **A statistical/stochastic oracle is a named green only in a stated regime, and only below the existing
> four.** Where a quantity is a quantile or expectation of a simulated distribution with no closed form,
> cross-check, or requirement-identity, it may be anchored by (a) an **exact reduction** to a closed-form
> risk number in a degenerate regime (Gaussian VaR/ES) with a **convergence rate** approaching it (the T25
> detector) and a **companion** in the non-degenerate regime (T39); (b) a **coverage/backtest requirement**
> with a known null distribution (Kupiec/Christoffersen — a requirement oracle, §4); and, only where neither
> reaches, (c) a **twin-MC band with its resolution asserted** (T17) over a **step-wise-oracled procedure**
> (T18), the regime stated and its degradation measured (T66/T67). The order of preference extends to:
> closed form > cross-check > self-consistency > trusted mark > **reduction-with-rate > coverage-requirement
> > resolution-asserted twin-MC band**. A number anchored by (c) alone carries its regime and its band
> resolution in the suite, and the suite **states** what the band cannot resolve (the F-5.3 satisfied-clause
> trap). Nothing is anchored by a convergence *figure* — the rate and the band are measured, never read off
> a plot (§4 unchanged).

This is an *extension*, not a loosening: it adds three named oracle kinds below the existing four and binds
each with the project's own hardest rules (resolution, regime, step-wise procedure, no-plot). The method's
rigour does not drop; it gains a disciplined floor for the one place closed forms run out.

## Standing premises (R5)

1. **The P&L distribution must be NON-DEGENERATE — a real spread, not a point mass.** The degenerate-fixture
   family applied to a distribution (T29's distributional-symmetry shape, the seventh): a VaR fixture whose
   shocks are symmetric/driftless, or whose book is insensitive to the risk factors drawn, makes the VaR
   oracle blind to the sign and the tail. Assert the fixture breaks the symmetry the mutation would exploit.
2. **The backtest fixture must have enough observations for the coverage test to have POWER.** A coverage
   test on ten days cannot reject anything (the null-needs-averaging rule, T21 — an oracle whose expected
   answer is "coverage holds" is the one a short sample most easily fakes). State the sample size at which
   the committed test resolves the exception rate it claims to.
3. **Every exact-in-the-limit reduction needs its non-degenerate companion** (T39), and the companion must be
   non-degenerate in the *specific* parameter the reduction zeroes (the Gaussian limit kills the tail
   fatness, so the companion is a heavy-tailed draw, checked by the rate where the error is an order loss).
4. **The standing invariant-6 / historical-flow and R-track premises carry** — a book repriced across a
   distribution is still repriced under invariant 6; the MC-estimate-carries-its-SE contract (§3.7) extends
   to a VaR estimate carrying its simulation error.

## The tranche spine (order; ruled per-tranche at build — PROPOSED)

- **R5.1 — the P&L distribution + parametric VaR/ES (the closed-form anchor first).** Build the parametric
  Gaussian VaR and ES as closed forms (reusing `Φ⁻¹` and `φ` — the ES is a **tail mean** `E[L|L≥VaR]`, not
  the CVA `normal_positive_part` `E[(·)⁺]`, a different partial expectation; corrected at the T128 spec), and the simulated
  P&L distribution of a book over a horizon (reusing R3's shocked-snapshot reprice). Oracle: the simulated
  VaR **reduces to the parametric one in the Gaussian limit** with an O(1/√N) rate + a heavy-tailed
  companion. *This tranche needs NO §4 extension — it is the reduction-with-rate, existing gate.* It is also
  the proof that the extension is gentle: the first R5 number is closed-form-anchored.
- **R5.2 — historical VaR + the backtest requirement.** Historical simulation (empirical quantile of a
  repriced history) and the Kupiec/Christoffersen coverage tests as **requirement oracles** with known null
  distributions. *This tranche uses the (b) half of the tier — a requirement oracle, arguably inside the
  existing gate already.*
- **R5.3 — variance reduction / importance sampling for the tail** (`KROESE` ch 9–10). Unbiasedness proved
  first (T19), the variance ratio measured (T21), the tail estimator anchored by unbiasedness + rate. Existing
  discipline.
- **R5.4 — the genuine (c) case, if a target pulls one.** A simulated risk number in a non-reducible regime
  accepted by a resolution-asserted twin-MC band over a step-wise-oracled procedure — *only* if a product
  worth having needs it and no reduction/requirement reaches. May not be pulled in R5 at all (the tier is
  ruled; it is built only on a real pull, §1/§6).
- **R5.5 — the capstone: a book's risk report over a horizon.** VaR + ES + the backtest, on a multi-product
  book, tying R1–R5 — "represent, value, risk (by greeks, by scenario, over its life, and over a
  distribution) a position." The structural analogue of the R4 live-book capstone. **Closes the structural
  track → 1.0 is in reach.**

## Sources

- **`PAGES-2018`** (`in-hand`) — *Numerical Probability*. SDE discretisation with weak/strong **rates**,
  MC estimators, variance reduction, quasi-MC — "convergence rates and error bounds, the native language of
  the oracle gate." Flips to `worked-from` at the first tranche that genuinely **transcribes a result from
  it** — **not R5.1** (corrected at the T128 spec): R5.1's convergence rate is the tree's existing MC
  standard error, not a new PAGES theorem, so citing PAGES there would be reference-by-inference (§7).
  Likely R5.3 (importance sampling). The strongest oracle-fit of
  the numerical-methods shelf.
- **`KROESE-TAIMRE-2011`** (`in-hand`) — *Handbook of Monte Carlo Methods*. Ch 5 (process generation), ch 9
  (variance reduction — **importance sampling is new to the tree**, oracle-able by unbiasedness + ratio),
  ch 10 (rare-event / tail importance sampling). The derivation-rich handbook behind Jäckel; cross-checked
  against, not rebuilt, where the MC foundation already exists.
- **The VaR / ES risk-measure DEFINITIONS — anchored by `CREPEY-2026` (`worked-from`).** Checked
  2026-12-27: Crépey is the one held text on risk measures (subtitle "…Risk Measure…"; ch VIII is the
  expected-shortfall economic-capital chapter). The honest boundary `out_of_method.md` already draws holds
  here: the ES/VaR **definitions** (`VaR_α`, `ES_α = E[L | L ≥ VaR_α]`) are **oracle-able closed-form
  functionals** — the same shape as the Bachelier positive part already in
  `credit_valuation_adjustment.py` — even though the chapter's case-study *numbers* are `out_of_method`
  (MC/ML, figures). So the definitions are citable; the simulation of them is the tier. The parametric
  Gaussian quantile reuses `Φ⁻¹` (`ACKLAM-2000`, built T20a) and needs no finance source.
- **The BACKTESTING coverage tests (Kupiec POF, Christoffersen) — NO dedicated source in hand (checked
  2026-12-27); a real acquisition/derivation call for R5.2, flagged for Bernardo.** None of the held shelf
  carries them: `PAGES-2018` is numerical probability (SDE rates, MC, quantization — no VaR/backtesting),
  `KROESE` ch 6–8 is MCMC/estimation, and no QRM/risk-measures text (McNeil–Frey–Embrechts or similar) is
  in-hand or even named-but-not-in-hand. Three routes, Bernardo's to pick when R5.2 is reached (not before —
  R5.1 does not need it): **(a)** confirm `KROESE` ch 8 (estimation) prints the likelihood-ratio test
  machinery the POF statistic is an instance of, and cite it (read-first, the T72 figure-only lesson);
  **(b)** rule the coverage-test statistic **foundation-level / derivable** — the Kupiec POF LR is the
  binomial likelihood-ratio `−2 ln Λ ~ χ²(1)`, elementary enough to derive-and-oracle like Box–Muller or
  the `norm_cdf` tail, pinned by its known null, no finance source needed; or **(c)** acquire the standard
  QRM reference. Most likely **(b)** — the test is elementary statistics, not a finance formula — but it is
  a §4/§5 ruling (does a statistical test earn a foundation-level derivation the way a transcendental does?),
  so it waits for the R5.2 spec, not assumed here. The §4 tier's (b) half (backtest-as-requirement-oracle)
  stands regardless; this is only *which anchor* pins the test statistic.

## After R5

R5.5 closes the structural track. With R1–R5 built, the library can **represent, value, and risk a position**
— price + greeks + calibration + scenario/P&L + lifecycle + distribution — for the asset classes carried, through
the §0 provider-agnostic representation. That is the **1.0 purpose** (§1). The re-audit at the R5 close is
where 1.0 is assessed against its definition, not a module count. The two-track rule continues to hold `0.x`
through any further literature arcs beyond 1.0, but the structural destination is reached.
