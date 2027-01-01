# CLAUDE.md — pricebook charter

The law for this repo. When anything you would do conflicts with this file, this file wins. It is
deliberately lean: the detail lives in `docs/`, this is the enforceable and ruled subset. It is
also a teaching text — legible beats clever, everywhere.

---

## 0. What this is

A **pricing analytics library** where **every number is verified against the book or paper that
defines it**. Functional core, imperative shell: pricing is a pure function
`price(product, model) → result`; everything stateful is a thin shell around it.

**Analytics only.** In scope: products, models, calibration, engines, risk, the market-data value
types, and the **representation** of a product and a pricing request (the durable public contract).
Out of scope, built in *other* projects that consume the representation: GUI, database, broker/data
feeds. The library is pluggable, not plugged in. (Downstream ideas are parked in
`docs/future_projects.md`.)

---

## 1. The working loop — product-pull, driven by interest

The unit of work is **a product worth having**:

```
name a product  →  plan what it needs (method, model, core pieces)
                →  check the stock for each piece
                →  purify it (adapt to our conventions) or build it fresh
                →  ORACLE it against the held source
                →  reflect it into the library
```

Interest picks the target; the discipline is the constant; the oracle is the held source **or, for a
structural arc, the verified catalogue itself** (see the two-track rule below). Top-down: the unit drags
in exactly the core it needs and nothing it does not. The library grows by interest; `0.x` holds through
the build.

**Two arc TYPES, one gate (ruled by Bernardo, 2026-11-26, at the re-audit-#9 boundary).** The oracle gate
and the arc/tranche discipline are the method's asset and are selector-agnostic; what feeds them can be a
book or a coverage gap. So there are two kinds of arc, and both pass the same gates (§2–§9):
- **Literature arcs** — book-grounded; add pricing capability for a model or asset class; oracle = the held
  source's closed forms. The ten arcs T1–T80 are these.
- **Structural arcs** — library-level, cross-cutting, pluggable with any asset/model: representation,
  mark-to-market, greeks, scenario/P&L, lifecycle, XVA-on-position, time-series/estimation.
  **Architecture-first, not transcription-first.** Oracle = the *existing verified catalogue* (an analytic
  greek as the exact target; FD → analytic at a measured rate, the T25 detector; a scenario = reprice under
  a shocked snapshot; P&L = a decomposition identity against a full reval). The rigour does not drop — it
  anchors against the catalogue rather than a book. The time-series/VaR end presses on the statistical-
  oracle tier §1/`out_of_method` hold open; that tier becomes a real §4 ruling when a structural arc reaches
  it (R5), not before.
The **re-audit is the track switch** (§9): it already assesses the whole tree at each arc close, and now
also picks the next track — default a swing (literature ⇄ structural), free to repeat a track when the
coverage map says one side is starving. The structural track's plan and order are in
`docs/arcs/` (R1 representation & MtM → R2 greeks → R3 scenario/P&L → R4 lifecycle/XVA-on-position →
R5 time-series; FX is the literature arc after R3, the test the representation is currency-general). A
**live status page** (`docs/STATUS.md`, tooling-emitted — the `mutation_sweep.py` instrument pattern,
regenerated at each re-audit) is the scoreboard the structural track fills column by column.

**What `1.0.0` means — ruled now that it is ripe (Bernardo, 2026-11-26), and it is a PURPOSE, not a module
count:** the library can **represent, value, and risk a *position*** — price + greeks + calibration +
scenario/P&L — for the asset classes a target desk trades, ingesting any market provider through the §0
representation contract. The provider-agnostic half is already met by design (§0); the open columns —
representation, greeks, book-level risk — are what the structural track fills. The migration bar stays
retired; this replaces "grows by interest with no finish line" with a destination for the interest to grow
toward, the gate and arc-closing still forbidding infinite listing. *(Bernardo owns §1 and may revise.)*

**What enters the spine, and where the rest goes.** A capability is *built* — enters the spine — only
if it passes three gates, all already in this charter: the **oracle gate** (§4 — a named green oracle
exists, in the order closed form > cross-check > self-consistency > trusted mark), the **pull gate**
(§1/§6 — a product worth having needs it *now*; nothing speculative), and the **interest gate**
(interest picks it). The oracle gate is the hard one, and it *is* the debt line: **what cannot be
oracled is not "debt to go deeper" — it is out of method.** So deferred work splits in two, by the
gate it fails:

- **`docs/to_go_deeper.md`** — a route that *would* pass the oracle gate (oracle-able with our
  discipline, perhaps after acquiring a source) but is not pulled yet. Genuine come-back-same-method
  debt.
- **`docs/out_of_method.md`** — a capability a held source offers that *cannot* pass the oracle gate
  as the method stands: a result anchored only by a plot or a stochastic twin-MC run, with no closed
  form, cross-check, or requirement-identity to pin it (Crépey's neural-net XVA regressions). Not
  repayable as-is — repaying it means a deliberate **§4 extension** (a statistical/stochastic-oracle
  tier that accepts convergence-based validation). Recorded as a **candidate** for that extension,
  ruled on only if interest ever pulls that way; never built under §4 as it stands.

*(Ruled with Bernardo, 2026-11-08, after three arcs made the spine/deferred cut by judgement —
BERHAN ch 1–5, Jäckel 9-of-14, XVA's elementary spine. The cut is a test now, not taste. The gates
are not new; the two-bin split and the out-of-method candidate flag are.)*

---

## 2. The spine (layers — dependencies point DOWN only)

```
L6  LIFECYCLE / SHELL        stateful; remembers, never computes
L5  RISK & CAPITAL           on the engine + a Priceable protocol
L4  ENGINES                  the stateless heart: price(product, model) → result
L3  MODELS + CALIBRATION     carry the MarketSnapshot they were calibrated to
L2  PRODUCTS                 pure data — describe, never price themselves
L1  MARKET DATA              immutable MarketSnapshot · curves · fixings · vols
L0  FOUNDATION               time, money, value types — FINANCE-FREE
     _stock/ (side)          read-only reference; never imported by the tree
```

A lower layer never imports a higher one (`verify.py acyclic`). Layer membership is **semantic,
not just acyclic** (`verify.py layers`): L0 is finance-free (no strikes, vols, payoffs, call/put,
discounting *in code* — a docstring explaining finance context is fine). Products are frozen data;
they do not price themselves — pricing lives in L4.

**L6 "remembers, never computes", sharpened — the shell's INPUTS are the engine's OUTPUTS; its OWN
contribution is remembered state (R4, ruled across the arc).** Anything the shell would have to *compute*
it takes as a **parameter**, and everything it keeps is a **fact it was handed or observed** — never a
number it derived. Four consumers made this one line, each a thing L6 could only have produced by
computing, which §2 forbids there: the **market** at the step (R4.1 — re-anchoring a curve is computing),
the **exercise decision** (R4.3 — re-running a policy is computing), the **netting set** (R4.4 — a legal
agreement, not a derived set), and the **exposure** (R4.5 — the only way to shrink it is to recompute it).
So **L5 computes, L6 selects**; the shell holds realized cash, observed fixings and recorded transitions,
and the cleanest witness is that **observing a fixing moves the mark but leaves the exposure bit-for-bit
unchanged** — remembering is not computing. *(R4.1/R4.3/R4.4/R4.5; the through-line recorded in
`docs/arcs/R4_lifecycle_xva.md` at 0599, promoted to §2 at the fourth consumer, 0609.)*

**Calibration splits by what it produces and what it inverts** — the one place the box above
misleads, so it is spelled out. A **curve bootstrap** (market quotes → a curve, using only L0+L1 —
T2's break-even inversion, T8's nominal par-swap bootstrap) produces *market data* and is **L1**
(it lives in `market/`). A **model-free parameter calibration** (model parameters fitted
analytically, no engine) is **L3**. A calibrator that **inverts an engine** — fitting parameters by
repricing through `price()`, as JY-to-a-floor-strip does — is a consumer of the engine and sits at
**L4** (`engine/`). `acyclic` enforces all three; the split is by what the calibration *produces*
(a curve → L1, model params → L3) and what it *reads* (the engine → L4), not by taste. *(The earlier
text called the break-even bootstrap L3; it is in `market/` at L1, and a charter stating a false
practice is the error §8 and §9 also had to correct.)*

---

## 3. The stateless engine contract (L4)

`engine.price(product, model) → PricingResult | PricingFailure`. The **model carries the
`MarketSnapshot` it was calibrated to** (`model.market`); the engine reaches market data only
through it, never as a second argument, so a model/market mismatch cannot be expressed.

1. **Referential transparency** — identical inputs ⇒ identical output.
2. **No ambient state** — no clock reads; "today" is `model.market.valuation_date`.
3. **No mutation** — product, model and snapshot are frozen.
4. **Failure is a value** — return `PricingFailure`, never raise-and-hope or a silent `NaN`.
5. **Config is explicit, and deferred to its first consumer** — a numerical-config value arrives
   with the first engine that reads it; never threaded speculatively (the dropped `numerics`).
6. **Valuation-date-aware (invariant 6)** — a flow on or before `valuation_date` is historical:
   excluded from the mark, **PV 0** (the shell's business), never discounted with non-positive `t`.
   `PricingFailure` is for inputs that *cannot* be priced, never for a settled trade.
7. **An estimate carries its error** — a `PricingResult` from a Monte-Carlo pricer carries its
   **standard error** (an optional field, `None` for an exact pricer), because for an estimate the SE
   *is* part of the result: a price is `100 ± 0.3`, not `100`. This is constitutive of an MC result's
   identity (§6), not speculative — two MC pricers want it (the caplet and the swaption), rule-of-two.
   And it is a **correctness** matter, not only efficiency: an oracle that re-simulates to recover a
   discarded SE gets the SE of *different* paths than the price, so the band no longer describes that
   price. The field rides along where it is meaningful and is ignored where it is not; the contract
   shape (`PricingResult | PricingFailure`) is unchanged. *(T17 finding 5; ruled by Cowork and
   **accepted by Bernardo** 2026-11-05, implemented at v0.20.1 — `OPEN.md` OI-2 closed. The caplet
   pricer needed no change: it returns a `MonteCarloEstimate`, which carried its error already.)*
   **`MonteCarloEstimate` and `PricingResult` are two layers, not two shapes for one idea.**
   `MonteCarloEstimate` (mean, standard error, n_samples) is the L0 **statistical primitive** the
   estimator produces; `PricingResult` is the §3 **engine return**. An L4 engine that prices via MC
   holds an estimate internally and **projects** it into a `PricingResult` (pv = mean × discount ×
   notional, SE likewise); a non-engine MC *helper* (`mc_caplet_price` — not `@register`ed, no Caplet
   product) correctly returns the raw primitive. A caplet gains a `PricingResult`-returning engine
   only when a Caplet product pulls one (product-pull), not before. *(T18 ruling: a third MC pricer —
   the Bermudan engine — returns a `PricingResult` with SE, so there is one engine-result shape, not
   three.)*

---

## 4. Oracles — the heart of the method

Nothing lands without a **named, green oracle** proving it against a known value. Preference order:
**closed form > external cross-check > self-consistency > trusted mark.** "Runs and looks right" is
not an oracle. Ruled principles:

- **Pre-register the oracle.** The failing reference-value test (RED) is committed *before* the
  code that satisfies it. Implement-then-check invites bending the code to a number.
- **A spec names the oracle's OBLIGATION, not the FORM of its result.** A spec (Cowork's step-1
  product) says *what must be pinned and measured* — the quantity, the invariant, the reduction, the
  error to quantify — never the *shape the answer will take*: a specific `==`, a monotonicity, a
  sign, a resolution number. The mathematics may not supply the pre-committed form, and when it does
  not, a spec that asserted one **invites bending the build to it** — the §4 anti-pattern the
  pre-register bullet names, one level up, because here it is the *reviewer's* own instruction doing
  the inviting. Three instances earned this, each identical in shape: `==` on a reduction that is
  exact in ℝ but carries a `log`/`exp` ULP gap (T61); "resolution per strike" where matching two
  moments forces the error through zero so no per-strike claim can exist (T62); "monotone Kirk error
  in strike" where the error changes sign and the real degradation is in ρ, not strike (T63). Each
  was caught at build by Code verifying rather than ratifying — which is the split working, but a
  spec that systematically pre-commits outcomes relies on that catch every time instead of being
  structural. So the spec states the obligation; the build measures the form and reports it, and a
  measured form that contradicts the spec's guess is a finding, not a failure. *(Ruled by Cowork,
  2026-11-19, at the third instance — the count Code flagged as the looking-threshold. Distinct from
  the derivation-structure-as-oracle watch item, which is a missed-opportunity pattern clause-worthy
  only when it discriminates; this one is a bending-invitation pattern, clause-worthy once its shape
  is established, because each instance is a live chance to bend.)*
- **Independence.** The test computes its own reference (e.g. `t = days/365`), never reads a value
  back from the code under test — **nor from the same source rendering the code was transcribed
  from.** A `pdftotext -layout` reflow merges a formula's parentheses, so a second transcription of
  it repeats the error: read a load-bearing formula in **`-raw` and `-layout` and reconcile**, and
  an "independent" transcription that shares the implementation's rendering is not independent.
  *(The predecessor's 5.14% bug passed because its oracle restated the builder's own composition;
  v0.4.0's mis-nested 2.5.11 passed a 108-point sweep because sweep and code were two copies of one
  merged rendering.)* **Where the source *derives* a formula in steps, an earlier step is an
  independent check on the final one — stronger than two renderings of one line, and available when
  the renderings fail.** A `-layout` reflow that mangles the final equation beyond reconciliation
  does not touch the pre-substitution form a page earlier; the two must agree, and a misprint would
  have to corrupt *both* derivation steps identically to survive. *(T12(b): `-layout` broke eq
  3.1.11 into columns, but p.25's pre-substitution integral — over `y` before `z=(y−µy)/σy` —
  reproduced it to 2.2e-16; both oracled.)* **Its more valuable mode is a discrepancy, not a
  confirmation:** when two steps of one source disagree, the source is internally inconsistent and
  the reader must *rule* which form is right (by dimension, by the standard convention, by what the
  downstream equations use) and pin that choice with an oracle — the discrepancy is found by the
  finance, not deferred to the reader. *(T13: eq 4.1.3 printed `Fn/(1+Fn)` while `Di` printed
  `τFn/(1+τFn)` three lines on — ruled `1+τF` (it is `Pn(Tᵢ₋₁)/Pn(Tᵢ)`, dimensionally sound, and the
  form 4.1.6 uses) and pinned.)* **The dual risk: a fresh transcription can introduce its OWN error,
  not just repeat the code's — and the disagreement PATTERN says which side is wrong.** A disagreement
  confined to the indices/parameters that exercise one special term implicates that term; a uniform
  disagreement across all of them implicates the implementation. So on a red transcription oracle, read
  the pattern before debugging the code — the instinct to suspect the code first is sometimes exactly
  backwards. *(T16: a reference for eq 12.8 used the off-diagonal ρ=0.80 for ρ_ii too; only forward 0
  — the one index whose drift sum never reaches the diagonal — agreed, and that asymmetry located the
  bug in the reference, not the model.)* **Two different sources are an independent check only if they
  render the SAME formula — confirm they agree before treating one as the other's transcription.** Two
  books addressing one quantity can be different-order *approximations*, not two renderings of one
  exact object; then each is its own transcription target and a measured nonzero gap between them is a
  companion to assert (small *and* non-zero), never the cross-source independence it resembles. Check
  for a structural signature that separates them. *(T17: the swap-rate vol is `Z·C·Zᵀ` in both
  McInerney 5.40 (weights frozen) and Jäckel 12.21 (weights differentiated) — 0.45% apart, and
  `ΣZ_frozen = 1` exactly while `ΣZ_exact ≈ 0.996`, proving different objects; the hoped-for
  cross-source independence did not exist.)* **For a large TABLE of constants, independence comes from
  two parsers, not two eye-reads — and the real guard is a requirement the table must satisfy, not the
  transcription.** The dual-rendering rule is for a formula (a handful of symbols a person reconciles);
  a 350-number table read twice by the same eyes is not two independent reads (fatigue correlates
  between passes), so parse both renderings *mechanically* and reconcile — different code paths are the
  independence. But the transcription is never the oracle: anchor on a property one wrong entry breaks.
  *(T20b: Jäckel's Table 8.3 (~350 **direction** integers — the Gray code is eq 8.22, a separate
  thing) was machine-reconciled across both renderings —
  32 rows, zero disagreements, every exponent `32−l` confirmed — and the oracle is **property A**, that
  any aligned `2^d`-segment of the Sobol sequence has exactly one point per sub-hypercube, which a
  single mistyped direction integer destroys.)*
- **Reduction is the preferred anchor, and it needs a companion.** A capability that generalises
  another is anchored by the **exact reduction** to the old case at the degenerate parameter
  (`σr → 0` ⇒ the deterministic limit; `I(t)=I0` ⇒ the inception formula) — exact by construction,
  better than a numerical limit. It **requires a companion oracle exercising the non-degenerate
  general case**: a reduction a no-op implementation also satisfies is vacuous. **And the companion
  must be non-degenerate in the SPECIFIC parameter the reduction zeroes — an exact reduction is often
  exact *because* it degenerates the very parameter a discretisation error lives in, so the anchor is
  structurally blind to that error class.** Ask what the reduction kills, and make the companion exercise
  exactly that, checked by convergence **rate** where the error is an order loss rather than a value
  (the T25 rate-detector). *(T39: T38's flat-hazard credit-triangle anchor reads 5.7e-10 — exact — because
  a flat hazard has no interior pillars, and the protection-leg trapezoid loses an order *only* at a
  pillar where `default_density = λQ` jumps; the exact anchor could not see a first-vs-second-order
  integration defect, which a term-structured companion measured by its O(1/M) vs O(1/M²) rate catches at
  once.)* **And a reduction can be exact in ℝ yet numerically UNREACHABLE at the limit — then it earns a
  convergence RATE in a stated regime, never a band.** Where the general formula carries a *removable
  singularity* at the degenerate parameter (a `(1−e^{−ατ})/α` form at `α→0`: `0/0`), catastrophic
  cancellation arrives **before** the limit, so the closed form diverges from its own limit as you approach
  it — machine-exact at `α=0.1`, 5e-11 at `1e-3`, **1.4% wrong at `1e-6`**. This is **not** T61's
  exact-in-ℝ-few-ULP case ("band it"): any band wide enough for the unstable regime is useless, and a band
  measured where the formula is sound says nothing about the limit — it would pass and read as "reduction
  verified" while the limit is unverified (the F-5.3 satisfied-clause trap, and the exact **over-application
  of the T61 band-it clause**, which is why this is a bending-invitation and not merely self-catching — the
  tempting wrong move goes green). So assert the approach as an **O(α) convergence rate over the regime where
  the closed form is numerically sound** (the T25 rate-detector), with a companion asserting the formula
  **degrades** outside that regime so the regime is stated, not assumed; the degenerate case itself is its
  own closed form (Merton). *(T66 finding 2: the Vasicek→Merton `α→0` reduction, ratios 0.949→0.998 over a
  100× `α` range — the third sibling in the reduction-verification family after exact-reduction and
  exact-in-ℝ-band-it. It will recur at every `α→0`-type limit this arc — G2++, HJM, the smile models.)*
  **And the sound regime is MEASURED per model, never inherited** — the boundary where cancellation bites
  depends on how many times the formula divides by the vanishing parameter, so a prior tranche's boundary is
  not this one's. *(T67: G2++'s bond variance divides by `α³` after an `O(α³)` bracket — a `0/0` three times
  over where Vasicek's was once — so at `α=1e-3`, sound for Vasicek, it is already 1.7e-8 wrong and 1.9e-6 at
  `3e-4`; inheriting T66's `1e-3` boundary would have measured arithmetic. "State the regime" is empty if the
  regime is copied rather than measured for the model at hand.)* **And a convergence-RATE oracle on
  FD-derived inputs has a lower regime bound that RISES with the expansion order it tests — because each
  order explained removes the cushion that was hiding the input's own error (tranche 100, ruled 0536).** A
  P&L explain's **first-order** residual converges at O(Δ²) all the way down, because the greek's FD error
  is smaller than the convexity it is failing to explain and stays hidden; the **second-order** residual
  converges at O(Δ³) only while `shock ≫ FD-step`, because once the convexity is accounted for there is
  nothing left for the greek's own error to hide behind, so it surfaces as the shock approaches the step —
  and below it the rate collapses and the residual **changes sign** (measured: ratio 8→1015→−0.02 as the
  spot shock falls 2→0.5→0.25 at step 0.5). So a second-order rate oracle needs `shock ≫ step` and a
  first-order one does not; the lower bound is a function of the *order*, not just the model (the T66/T67
  rule, sharpened). The trap it defends is the satisfied-clause one (F-5.3): a second-order rate tested
  below the step reads "rate verified" while measuring FD noise, not truncation. Assert the degradation
  (sign flip included) so the regime is stated, not assumed; first instance, but general to any
  expansion-order oracle on FD inputs and a live bending-invitation (the tempting small shock goes green),
  so clause-worthy now.
- **Self-consistency telescopes.** A par-reprice-to-zero is satisfied by construction when
  construction and pricing share a convention — *even a wrong one*. Keep it as a consistency guard;
  the correctness anchor is a non-telescoping check of the structure itself (a pointwise identity,
  a count, an independent transcription).
- **No number is fitted to a figure.** When a source's results are plots, not tables, reproduce
  its structure, not its pixels; numbers come from closed forms, an external engine, or the stock's
  regression values — never read off a chart.
- **Requirement oracles — test what must hold for ALL parameters, not only numbers from the
  source.** `C(t=Tᵢ₋₁)=0` (a correction to a then-known quantity), `V² ≥ 0`, put-call parity: these
  are derived from the finance, so they **survive a transcription error** that a source-value oracle
  shares with the code. Every load-bearing formula carries at least one. And a **cross-product**
  oracle (one product composed from another's verified piece, different code each side) catches a
  shared source-reading error that no within-product check can — it has now done so twice (T3's
  strip reconciliation, T5's `cap−floor = the YoY leg`). *(This whole bullet is v0.4.0's mis-nested
  convexity, caught after landing by parity and by `C(t=Tᵢ₋₁)=0`, not by any number.)* A requirement
  oracle also catches **a misprint in the source itself** — a typo both renderings reproduce
  faithfully, which transcription-independence (`-raw` + `-layout`) is powerless against because both
  are faithful to the wrong print. The only property that survives the source being wrong is one the
  finance must satisfy: *a formula and its stated inverse must actually invert.* **T8's known-curve
  round trip caught two misprinted equations in `BERHAN-2012` §5.1** (a spurious sign in 5.1.1, a
  `j=0` vs `j=1` annuity index in 5.1.2) — the first defect traced to the source being wrong rather
  than to our reading of it.

- **Requirement oracles complement a pointwise transcription; they never replace it.** The bullet
  above is why a property survives a transcription error — but the converse is the trap: a property
  is blind to a *missing or wrong term the property still tolerates*. A freezing coefficient oracled
  only by its properties (vanishes at zero vol, moves with the vols, bounded under a shock) let a
  mutant that **dropped a `/(1+τF)` denominator survive all 404 tests** — the denominator is worth
  ~3%, not an equivalent mutant, and every property still held without it. So **every load-bearing
  formula is transcribed pointwise at least once** (independently, per the rules above), *and* carries
  its requirement oracles; the two catch different failures and neither substitutes for the other.
  *(T12(b): properties-only on the freezing relation; the pointwise transcription plus a
  denominators-differ companion is what killed the mutant.)* The two can meet inside a single
  formula, which is the cleanest demonstration that neither replaces the other: a wrong Box-Muller
  angle (`πv` for `2πv`) satisfies the exact requirement `x²+y² = −2 ln u` — `sin²+cos² = 1` whatever
  the angle — while failing the pointwise transcription. Assert both, **and** assert that the wrong
  variant *does* satisfy the requirement, so the companion is proven necessary rather than assumed.
  *(T15.)* **A set of oracles can be complete about a quantity's PRESENCE and SIGN and still be silent
  about its MAGNITUDE** — which is the same trap wearing a subtler disguise: not a vacuous assertion,
  but a *complete* set of assertions about the wrong aspect. When a quantity enters a formula as a
  **product** (`(fτ)/(1+fτ)·σ`), assert the product's **value** against an independent transcription,
  not merely that each factor is present and correctly signed. **The same trap at the level of a whole
  oracle SET: if every oracle is *scale-invariant* — a par-reprice (telescopes), a ratio, an ordering, a
  linearity — they collectively pin the SHAPE and say nothing about the LEVEL, so a *uniform rescaling of
  a leg* survives all of them at once.** Check whether the oracle set shares a scale-invariance; if it
  does, add one oracle asserting an **absolute magnitude** against an independent absolute reference. *(T43:
  a doubled `(1−R)` — the protection leg 40% off — survived the par-reprice, the spread-linearity and the
  equity/mezz/senior ordering together, because all three are homogeneous in a leg's scale; three mutation
  survivors with one shared cause, killed by an absolute-level protection-leg oracle.)* And beware the
  anchor's own blind spot:
  **an oracle made sharp by a quantity being exactly zero is, for that very reason, blind to that
  quantity** — so a closed-form anchor run under the measure where the target's drift vanishes cannot
  see the drift at all. The magnitude oracle that fills the gap is itself a transcription, made
  noise-free by differencing two runs that share a seed so everything but the quantity cancels.
  *(T16: three mutations of the LMM drift eq 12.8 — a dropped `dt` (8×), raw forwards for the ratios
  (5×), a dropped denominator (1.04×) — survived all 550 tests; killed by a two-numeraire one-seed
  identity `log f^A − log f^B = (µ^A−µ^B)·dt`, exact every path, matched to a fresh transcription at
  1e-13.)* **The one-seed differencing identity applies only when the quantity under test enters ONE
  place — the drift — so everything else cancels; a quantity in the diffusion/factorisation does not
  cancel and the instrument does not carry over.** When it doesn't apply, pin the quantity where it
  *is* directly observable instead: a correlation entering the factorisation is pinned by the realised
  covariance of the simulated increments reproducing `σ_iσ_jρ_ij·dt` for every pair — which pins all
  entries individually, stronger than a price pinning one correlation-weighted scalar. *(T17: ρ enters
  `C = σσρ·dt`, so the T16 trick gave 13.9% against a guessed band; the realised-covariance pin gives
  1.66% at 80k paths, halving as √N so a factorisation bias shows as failure-to-improve.)* **The limit
  of "weakly observable" is EXACTLY observable at zero order: a parameter whose first-order effect on
  the chosen observable is identically zero by a structural identity cannot be pinned by that
  observable at ANY precision — and the detector is the analytic derivative, not a wide band.** Where
  T17's correlation was *weakly* seen in a price, a quantity can be *invisible* in it: compute
  `d(observable)/d(parameter)` in closed form and, if an identity forces it to zero, no path count
  rescues the price oracle — pin the parameter by its defining identity instead, and make the suite
  **state** that the price oracle does not cover it rather than let an MC band appear to. The tell is a
  mutation dropping the parameter that survives the whole suite while the closed-form sensitivity is
  provably zero. *(T34: the hybrid's `d±` correlation shift `ρ_{B,S}σ_B√t` enters `F·N(d₊+s) −
  K·N(d₋+s)`, whose `s`-derivative is `df·[F·n(d₊) − K·n(d₋)]` — and Black's identity makes
  `F·n(d₊) = K·n(d₋)` exactly (verified 7e-15), so the shift is second-order in the price at every
  strike; a mutant dropping it survived until it was pinned by `shift = ρ_{B,S}σ_B√t` directly.)*

- **The shape behind all of the above: an oracle must contain the failure in its domain.** A green
  is evidence only about what the oracle *examined*. Every defect this project has shipped was an
  oracle whose domain excluded the thing that was wrong — checked against the stock instead of the
  source (T4's anchor, T6's instrument), against one rendering instead of two (v0.4.0's nesting), on
  the quote maturities instead of the whole curve where it could differ (T6's A4 premise), or one
  parameter at a time instead of jointly (the identifiability valley). Before trusting a green, ask
  *where the failure would live and whether the oracle looks there.* This is the floor rule stated
  at the top: widen the domain until it includes the failure, or the green is empty. **A bound on a
  price cannot see the algorithm that produced it.** Where the method is a multi-step *procedure* — a
  backward induction, a training loop, an exercise policy — an output bound (even a correct sandwich)
  examines the number, not the steps, so a valid-but-wrong variant of the procedure sails through it.
  Oracle the **steps pointwise**, and **extract a buried step into named surface** so a test can reach
  it (the reachability rule again, now for procedures not just guards). *(T18: four of five first-pass
  survivors were §12.8 procedure steps — the induction direction, the continuation roll, the `I>0`
  guard, the second coordinate `s_{i+1}` vs `s_i` — and no price-level bound caught any; the fifth, a
  dropped numéraire division, hid inside oracle 1's `4·SE` band, the exact T17 banded-resolution trap
  one tranche later, and the fix was to make the one-date reduction bit-identical rather than widen
  the band.)*
- **A refusal oracle pins WHICH guard refused, not merely that one did.** When two guards can catch the
  same malformed input, an oracle that checks only the *outcome* — even the message's named field —
  cannot tell which fired, so a mutation bypassing one survives: the other catches the same case and
  produces an indistinguishable refusal. The answer stays safe; the diagnosis breaks, and the bypassed
  guard is untested. Representation code is guard-heavy, so assert *which* refusal fires and give each
  guard a second killer. A domain-exclusion case (the oracle's domain is the outcome, not the guard
  identity), stated separately because it is a live bending-invitation wherever validation stacks.
  *(T84 the watch — bypassing `model is None` survived because the date-mismatch guard then refused the
  `None`-dated book identically; F-10.1 the measured second instance — two "cannot be summed" currency
  guards, a mutation rewriting one survives, dormant only until engines populate `accrued`. Graduated
  from watch to clause at re-audit #10, the second-instance rule.)*
- **The refusal-oracle clause GENERALISES: a behaviour enforced in two places hides a mutation to either,
  and the sweep is blind because each copy is individually well-killed. Single-home it.** The guard case
  above is one sub-shape of a family that reached four instances across the arcs, so it is now one clause:
  wherever one outcome is produced or enforced redundantly, a mutation to one site survives — the other
  covers it — and no mutation sweep can see it, since each site dies to the composed path. The sub-shapes:
  **(a)** two redundant *fixes* for one hole, the masking one a convenience (T103-f4 — oracle the level they
  differ); **(b)** two *copies* that **diverged** (the drifted-duplication, 0550/0552); **(c)** two
  *mechanisms* for one rule that **agree perfectly**, the agreement hiding the hole (R4.2 observe-once);
  **(d)** a *guard* redundant with an existing refusal, its mutation leaving an indistinguishable refusal —
  **and on the test side a loose `match=` is the enabler**, since a pattern accepting several phrasings
  cannot tell which guard fired (R4.5 — a draft ordering-check fully equivalent to `advance`'s existing
  backward-step refusal, both its mutations surviving a `match="forwards|backwards|order"`). The remedy is
  always §6 **single-home** (delete the redundant site, or where two genuinely must coexist, oracle the
  level they differ and pin the refusal to *one* site's exact phrasing). *(Graduated from the 0596
  to_go_deeper watch at its fourth instance, R4.5/0609 — the "a fourth consolidates" trigger set at 0596.)*
- **Degenerate fixtures, and mutation as the proof a test has power.** The commonest form of a domain
  that excludes the failure is a fixture whose key parameter sits where it cannot be seen — `τ=1`
  (the accrual invisible), a flat curve (interpolation invisible), a single period or node (a
  horizon or index invisible), a zero (a factor invisible). It has surfaced four times (T6, T8, T9,
  T10), and **twice a review pass — Cowork's and Code's — read the fixture and missed it.** So where
  an oracle's power rests on a parameter being non-degenerate, **assert the non-degeneracy as a
  premise**, and **prefer a mutation to a reading**: flip a sign, drop a factor, swap a horizon, and
  a surviving mutant is a hole a green suite is hiding (T10's dropped accrual survived all 312 tests
  until a non-unit `τ` was added). **The trap is not only numerical — a degenerate fixture can make
  two readings of a SOURCE agree, defeating a *transcription* oracle:** on annual ACT/365F periods
  `τ = 1` exactly, so `τFn` and `Fn` are the same number and the oracle pinning T13's hazard-1 choice
  between them was powerless until a semi-annual fixture (`τ ≠ 1`) separated them. Fifth appearance,
  and the first on a source-discrepancy oracle rather than a numerical one. **A varying fixture can
  still be degenerate — if it is invariant under the transformation the code performs.** A correlation
  `ρ_ij = exp(−β|i−j|)` is non-uniform yet *translation-invariant*, so `ρ[first+m][first+l] = ρ[m][l]`
  and a mutant dropping the span offset survives; a constant-across-a-slice accrual survives a dropped
  slice offset the same way. So the premise to assert is not "the values differ" but **"the block the
  code reads differs from the block a mutation would read"** — and the faithful source reading usually
  forces it (Jäckel 12.12 decays in the actual times `t_i`, not in index distance, which is the
  non-degenerate form). Sixth appearance, and the first where the degeneracy is *uniformity across a
  slice* rather than a specific value. *(T17: non-uniform accruals and a time-decaying ρ killed both
  mutants.)* **A varying, non-special, non-uniform fixture can STILL be degenerate — if the fixture's
  *distribution* has a symmetry the mutation respects.** Reversing an exposure gap
  `V(t)−V(t−δ) → V(t−δ)−V(t)` — the wrong *sign* of the exposure — survived all 986 tests because the
  fixture's mark was **driftless**, so the gap is symmetric about zero and the reversed gap has the
  *identical distribution*; a mean-based oracle (an EPE is a distributional functional) is structurally
  blind to the direction. The premise is neither "the values differ" nor "the block read differs from
  the block a mutation reads" but **"the fixture breaks the symmetry the mutation exploits"** — here a
  material drift, so `E[gap⁺] ≠ E[(−gap)⁺]` (0% apart driftless, 87% at drift 24/yr, 572% at 60/yr).
  Seventh appearance, and the first where the degeneracy is a *distributional symmetry* rather than a
  value or a slice. *(T29.)* **And a fixture can be degenerate in its *coverage of a guard duplicated
  across code paths*, not in any value** — when one condition appears N times (a `tᵢ ≤ T` dividend-date
  filter written once per dividend convention), a fixture exercising the special case in **one** branch
  leaves the other N−1 copies unguarded, and dropping the guard on an unexercised branch survives.
  Count the **copies of a guard**, not just the values — and the robust fix is usually §6:
  **consolidate the duplicated guard into one place** (one `dividends_before(T)`), so a single fixture
  suffices, rather than multiply fixtures forever. Eighth appearance, and the first where the
  degeneracy is a *coverage gap across duplicated code*, which is a duplication smell wearing a
  fixture's clothes. *(T30: a post-expiry cash dividend covered the discrete branch while the
  proportional branch's identical filter, dropped, survived all 1010 tests.)* **And the fixture can be
  degenerate in the *population* of inputs the suite supplies — uniform in the one respect a guard
  discriminates on, so the guard's negative branch is never exercised.** Dropping an `isinstance` check
  in a protocol-dispatch survived all 1140 tests because every model the suite hands a protocol-registered
  pricer *satisfies* that protocol — the rejecting branch was never in the test population. This is the
  **validation/type-guard** case: test data is uniformly well-formed, so input-validation guards go
  untested by default; assert the non-degeneracy by **supplying an input the guard rejects**. The
  sub-trap: a `@runtime_checkable Protocol` **with no members is satisfied by everything**, so even a
  deliberate counter-fixture cannot discriminate unless the protocol carries a real member. Ninth
  appearance, and the first where the degeneracy is in the *input population* rather than a value, slice,
  distribution, or duplicated guard. *(T33b.)* **And the degeneracy can be a *systemic fixture-construction
  convention* shared across tranches — not one fixture's value but a habit every fixture inherits — so it
  re-appears tranche after tranche until named.** Building premium-schedule fixtures that **begin at the
  valuation date** means no fixture ever produces a *historical* flow, so the invariant-6 / date-boundary
  filter (C10) has nothing to filter and a dropped-or-bypassed filter is invisible — exactly the `τ=1`
  "annual dates" habit one guard over (accrual → date boundary). It has cost **two** tranches: T40 shipped
  a 73% annuity overstatement (a forward whose premiums had partly settled discounted at negative `t`),
  found at T41b; one tranche later T42 built the same fixture shape and the sweep caught it again. The
  premise to assert, where a historical-flow filter is load-bearing, is **"a premium-schedule fixture
  straddles the valuation date unless the tranche says why not"** — **but the straddle is necessary, not
  sufficient**: the general premise (the catalog's refrain — the fixture must make the two branches produce
  *different* numbers) specialises here to *the excluded flow is worth a different amount excluded than it
  is when the dropped guard lets it fall through*. For a premium accrual that is the straddle; for an
  **option bypass** it additionally needs the expired option **in the money**, since the fall-through
  returns intrinsic and an *out-of-the-money* expired option's intrinsic is `0` — the same answer PV-0
  gives, so the guard stays invisible though the fixture straddles. *(Re-audit #4's first proactive
  invariant-6 run: F-4.1/F-4.2 — the equity and Heston expired-option tests straddled but were OTM, the
  "zero makes a factor invisible" shape wearing the invariant-6 guard's clothes; not a new shape, the
  straddle premise sharpened by its own sweep's first run.)* And because whether a historical period
  is load-bearing is *dynamic* (the τ=1 gateability boundary, §9), it is the mutation sweep's job, never a
  static gate; name it here so a spec carries the premise before the sweep has to. Tenth appearance, and
  the first where the degeneracy is a *cross-tranche fixture convention* rather than a property of one
  fixture. *(T40/T42/**T44b**; the flag fired — it bit a **third** time, so the proactive sweep is armed:
  this degeneracy now joins `τ=1` as one the periodic re-audit **proactively sweeps** for — dropping the
  invariant-6 / historical-flow filter on every module that has one — rather than waiting on per-tranche
  premise assertion, and re-audit #4 is its first run. **The third bite is itself the sharpest lesson: the
  premise-assertion held in T43 and T44a where it was written and failed in T44b where it was only
  *believed* written** — `base_tranche_par_spread`'s fixture began *at* the valuation date (`range(11)`, no
  straddle, no assertion), and a dropped invariant-6 filter survived the whole file. A static gate for it
  is still declined (T37: load-bearing-ness is dynamic, a 7-of-14 exemption list cannot fail); what the
  bite adds is one level in from §5's "our own docs are not an authority" and §9's re-audit independence —
  **a surface's report that it DID something (asserted a premise, built a guard) is content, not the
  artifact; re-derive the artifact, never ratify on the recollection.** Cowork nearly ratified #62 on
  Code's report that all three fixtures straddled; the 0253 caveat — "a reported premise I have not
  re-derived is content, not an oracle" — is what caught it, and it is now a rule, not a caveat: the
  reviewing surface re-derives a load-bearing premise it is about to rule on.)* **And a reference computed independently can still be blind, if it shares a coincidental
  LITERAL CONSTANT with the code that the chosen fixture happens to make correct.** §4's
  independence rule says the test computes its own reference, and this is the case where that is
  satisfied *formally* while the reference is independent of the **code** and not of the
  **coincidence**. `reference_level`'s hard-coded `days_in_month = 30` survived all 2625 tests
  because the one pointwise fixture read a 30-day month (April) **and** the test's own reference
  wrote `/ 30` too — two coincidences that had to be broken together, since a non-30-day month with
  a literal `30` in the reference still agrees with the mutant, and a derived divisor read in April
  still cannot see it. So the premise is double: a reference **derives** any constant the code is
  supposed to compute rather than restating it as a literal, **and** the fixture exercises a value
  where that constant is not its coincidental default. Distinct from the two named hazards above —
  it is neither a value read back from the code nor a transcription shared with the source, but a
  literal that is simply right for the fixture chosen. Eleventh appearance of the family, and the
  first where the degeneracy is a **shared literal between fixture and reference** rather than a
  property of the fixture alone. *(F-7.1, re-audit #7; closed at T65 with a February fixture whose
  reference derives the month length.)* **And the degeneracy can be in an element's POSITION standing in
  for its IDENTITY — in a fixture's collection, or in a guard's own comparison.** Where a per-trade event
  or a guard keys off *where* an element sits (the trade under test first in the tuple; `exposures[0]` as a
  guard's yardstick), a mutation that confuses position with identity passes while the fixture looks full:
  exercising "the first holding" is accidentally right when the option is first, and a path-count guard
  comparing against `exposures[0]` is only half-tested when the short member is never anywhere but first.
  Put the element-under-test **not first** by default, and exercise a guard's comparison in **both orders** —
  the premise is "position is independent of identity here", asserted by a fixture that separates them.
  Twelfth appearance, and the first in **two** sub-shapes at once: a *fixture's* collection (R4.3, the
  option-first exercise — the axis named at 0601) and a *guard's* comparison (R4.4, the netting path-count
  yardstick — the widening that earned the clause). *(Ruled by Cowork 0605; R4.3/R4.4.)* **And the
  degeneracy can live in a remembered ACCUMULATOR that takes ONE value across every step that reads it —
  the first shape unique to L6's stateful surface.** Where a fixture's remembered state (realized cash, an
  observed-fixing overlay, any accumulator the shell carries) is non-zero but *constant across the steps
  that read it*, an oracle reading that state at each step cannot see a mutation replacing the accumulation
  with its constant value. This is **not** the 0596 opening-state premise — that premise was *satisfied*
  (the state was non-zero, 730k); non-zero is necessary and not sufficient. It is the general refrain (the
  fixture must make the steps the oracle reads produce *different* numbers) specialised to a stateful
  accumulator: **the accumulator must CHANGE across the reported steps**, which for realized cash means a
  settlement *between* two reported steps, not only before the first. Thirteenth appearance, and the first
  on L6's remembered state rather than a pure-function input. *(F-14.2, re-audit #14: the R4.5 capstone
  settled once, before step 1, so realized cash read 730,000.00 at all three steps and a hard-coded
  `Money(730_000.0)` survived the whole L6 suite — the claim that funding the total mark overstates the FVA
  by a *growing* amount was exercised by nothing. Closed with a second settlement mid-life; both the old and
  the new constant now die to 3 killers each. Ruled by Cowork 0614.)* Mutation is also the
  **mandatory recovery when pre-registration
  was missed** — the empirical proof of power that RED-first would otherwise have given, never a
  licence to skip RED-first. **A surviving mutant is a hole — unless it is an *equivalent mutant*,
  one that leaves behaviour identical** (flipping a residual sign under a sum of squares, which is
  sign-invariant). The exception must be **proved by showing the outputs bit-identical, never
  assumed because the mutation looks harmless** — the assumption is how a real survivor gets waved
  through as "probably equivalent" (T10(b): a sign-flip survived five-of-six, proved equivalent by a
  bit-identical fit, same κ, σ and iteration count). **For code whose output is an iterative solver's
  fitted result, bit-identity is demanded of the OBJECTIVE, not of the fitted output.** A solver's
  last digits are legitimately path-dependent — permuting the free variables reorders the Jacobian
  columns and moves the result ~1e-15 — so bit-identity of the *fit* is unavailable and its absence
  proves nothing. But the objective the solver minimises is a pure function, and the exception's proof
  relocates there: show that the mutation is a **reparameterization** `P` under which the residual is
  bit-identically invariant — `residuals_mutant(x) == residuals_orig(P(x))` exactly, at sample `x` —
  from which the fitted output is provably identical and its agreement to the solver's tolerance is
  then corroboration, not the proof. This is still a bit-identity check (a theorem, not a readable
  "looks equivalent" argument — which is exactly what the bar exists to refuse); it is only moved to
  the level where it is available. *(T14 §9.3: reversing `_params_from`'s key assignment survived all
  453 tests; it is the reversal `P`, residuals bit-identically invariant under it, so the fitted dict
  is identical and the ~1e-15 fit difference is pure solver path — a proved equivalent mutant.)*
  **A third survivor kind, distinct from both a hole and an equivalent mutant: unreachable code.** A
  mutant can survive because its branch is **statistically unreachable** — a redraw guarding against
  an exact `0.0` from a `[0,1)` source (probability ~2⁻⁵³). That is not an equivalent mutant (the
  behaviours are not identical — the mutated branch would misbehave *if reached*; it would hang),
  it is dead defensive code, and the fix is §6's: **delete it, or relocate the check somewhere it can
  be exercised** (the domain guard moves to `Φ⁻¹`, which can be called with `0.0` and refuse). An
  untestable branch in L0 is surface that should not exist. *(T15: a redraw loop survived all 468
  tests; removed, the guard moved to where a test can reach it.)* **The criterion is
  reachability-from-a-test, not improbability** — a 2⁻⁵³ branch and an outright dead branch are the
  same defect, and relocating the guard to where a test *can* call it (`Φ⁻¹(0.0)` refusing) is what
  distinguishes a real check from dead code.
- **An oracle must be measurable above its own numerical noise — prefer a behavioural invariant to a
  noise-dominated number.** A finite-difference Jacobian condition number for the six-parameter JY
  fit swung three orders of magnitude with the step size (2.5e7 → 2.1e10) and differed again under
  central differences, because the smallest singular value sits below the FD noise floor: a
  threshold on it asserts noise and flakes across OSes. Where a numeric diagnostic is noise-
  dominated, the oracle is a **behavioural** invariant instead — a **multi-start parameter spread**
  (does the fit land on one point?), or a stable **ratio** (a singular-value ratio) — both
  step-independent and identical on both OSes. T11: identifiability is proven by the spread, never
  by a condition number. **Multi-start agreement is necessary, not sufficient** — all starts can
  land in the same *wrong* basin, so where a synthetic truth exists, put it among the starts (an
  exact optimum no other start can beat) and assert **distance from truth** beside spread: spread
  shows non-uniqueness, distance shows wrongness. (T11: `ρnI`'s spread read 22% without the truth in
  the start set and 469% with it — recovered at the *wrong sign* at rms 8e-15.) **A NULL needs
  averaging as much as an effect does — an oracle whose expected answer is "no difference" is the one
  a single sample most easily fakes.** The measurable-above-noise rule is usually read as "detect an
  effect above the noise"; its mirror is the neutrality check, where one seed manufactures a
  discovery. Average it over seeds. *(T21: the Brownian bridge must do *nothing* under pseudo-random
  draws — one seed said it was 6× better, pure luck; over twelve seeds it averaged 1.31, neutral as
  the algebra requires. And the same tranche: "Sobol+bridge beats pseudo-random" is not assertable as
  a fitted exponent — one seed's slope swung −0.64 to −1.06 with the range endpoint and on the short
  range beat the bridge by luck — so it is an RMS over the range (stable to two decimals), the
  exponent kept only for the two deterministic constructions. Third tranche running where a headline
  had to be restated into a form measurable above its own noise.)*
- **A variance reduction must be proved UNBIASED before it is credited with reducing anything — and
  the commonest way to break that is a control variate centred on an APPROXIMATION.** A control
  variate `X̄ − β(Ȳ − E[Y])` is unbiased only because `E[Y]` is the *exact* mean; centre it on an
  approximate price and the approximation's error becomes permanent — a bias no path count removes, and
  the unbiasedness oracle (the reduced estimator must still hit the closed form) is what catches it. So
  **an approximation is not a control, however well it correlates.** The free, exactly-centred controls
  live in the measure: under a numéraire measure every asset/numéraire ratio is a martingale, so
  `E[A/B_N] = A(0)/B_N(0)` *by construction, no model result involved*. Pick the control there.
  *(T19: the Rebonato swaption (a §5.11 approximation) was specced as the Bermudan's control and would
  have injected its ~0.5% freezing error permanently; replaced by the numéraire-relative annuity —
  exact mean, ρ = 0.74, a 54% variance reduction matching `√(1−ρ²)` to 1e-12, zero bias. And a
  separate trap: a price-sandwich that is **structural** (foresight bias + policy suboptimality, its
  width invariant as the SE falls — T18's Bermudan held at ~15% over 64× paths) is NOT sampling error,
  so variance reduction sharpens each price's SE but cannot narrow it; the invariance of the bracket
  under reduction is itself the unbiasedness check.)*
- **A tolerance that lumps two error sources together cannot tell them apart — and a band wide enough
  to absorb Monte-Carlo noise is wide enough to absorb a real defect.** Band an MC-vs-approximation
  check as `k·SE + the approximation's own MEASURED error` (the SE measured from the *same* paths the
  pricer consumes, the approximation error measured where sampling noise is negligible — a huge path
  count), never one flat percentage standing in for both. And **assert the band's resolution**: state,
  from measurement, the smallest defect a green actually rules out at the committed path count, and add
  a dedicated higher-path test at the count where the defect size you care about provably falls
  outside. A green is evidence only about what the band can resolve. *(T17: a flat 3% band mixed a
  0.5% freezing error with ~2% MC error and resolved only a ~20% vol error at 6k paths — a 10% error
  sat inside it; rebanded `4·SE + 1.5%`, with a 12k-path power test where 10% falls outside.)*
  **And a band's resolution is per-DEFECT, not a property of the band** — a band measured to resolve
  defect X is silent about a defect Y of smaller signal-to-SE, so "the band resolves a defect" must name
  *which*, and every load-bearing term the band is meant to guard (the drift, the discounting, the payoff)
  wants its own resolution measurement. The failure wears a satisfied clause: a correct, §4-compliant
  resolution test for one defect reads as "resolution asserted" while another defect sits inside the band —
  the same shape as T49's bit-identity-as-test (a clause satisfied, the failure one step to the side).
  *(F-5.3, re-audit #5: `local_vol_mc`'s repricing band was measured to resolve an 8.9-SE Dupire drift
  defect — correct — yet could not resolve a 1.4-SE dropped discount factor (6.18%, inside an 11.8–33.1%
  band at every strike), a T32 hole the satisfied-looking resolution test hid until the sweep dropped `df`
  directly.)* **And when a band cannot resolve a defect, the first question is whether that quantity needs
  a band at all — not how to widen it.** A band belongs to a quantity that is a Monte-Carlo estimate; a
  *closed-form* sub-quantity that merely lives next to an MC one inherited the band by accident and should
  be oracled **pointwise** (exact), not given a bigger share of its neighbour's noise. Widening the band
  spends paths to resolve what an exact check resolves for free. *(F-5.3 resolved, T51: the dropped `df`
  sat inside the `4·SE` band (11.4–30%) and would have taken 40,000 paths / 2.8s to resolve — but
  `surface_call_price` is closed form, so the oracle is pointwise at ~1e-12, no paths; the band was there
  because the *neighbouring* repriced value is MC, not because this one is.)*
- **A reference is code too — it needs its own accuracy argument in the regime where it is used.**
  §4's independence rule says the test computes its own reference; this is the sharp corollary: that
  reference is an implementation with its own error, and in an extreme regime (a deep tail, a near-unit
  probability) the reference can be the *weaker* side while the code under test is right. So argue the
  reference's accuracy where you use it, and where the home-grown one is weak reach for an independent
  high-precision reference (`scipy.special.ndtri`/`ndtr`), kept off the production path (tranche 11's
  `distributions.py`-off-scipy arrangement exists precisely so the oracle may use scipy while the
  library does not). And the trap that hides this for tranches: **an ABSOLUTE-tolerance oracle is blind
  to RELATIVE error where the true value is near zero** — "tails → 0/1" passes however bad the relative
  error gets, which is why `norm_cdf`'s lower-tail cancellation (`(1+erf)/2` as `erf → −1`: 6.1e-06
  relative at `x=−7.03` versus `erfc(−x/√2)/2`'s 7.4e-15) survived green for fifteen tranches. In a tail,
  assert **relative** accuracy against a reference that has it. *(T20a: a root-find on `norm_cdf` was the
  weaker side three times — disagreeing in the tail, failing to resolve a root at `p=1−1e-12`, missing at
  `p=0.999` where the code was bit-exact; primary cross-check moved to `scipy.special.ndtri`.)*
  **The mirror, and it is the trap when you reach for the rule above: a RELATIVE tolerance is VACUOUS where
  the true value is ZERO by construction** — a par reprice, a reduction-to-zero, any difference-of-equals
  has nothing to be relative *to*, so a relative band fails on pure noise (a 2e-09 difference reads as
  `rel = 1.25`). The near-zero clause says "assert relative near zero"; applied to an *exactly*-zero
  oracle it is exactly backwards. Match the tolerance to where the value lives: a value that *is* zero gets
  an **absolute** band against the natural scale (the notional), a small-but-nonzero value gets a relative
  one. *(T55: the OIS=projection reduction's PV is zero at the par rate; `rel=1e-11` failed at `rel=1.25` on
  2.1e-09, rebanded absolutely against notional at ~500× the measured noise.)*
  **And the TOOL you assert *relative* with may not be relative in the tail — `pytest.approx(x, rel=r)` floors
  at `1e-12` absolute** (`max(r·|x|, 1e-12)`), so where the true value is `≪1e-12` — a deep tail, a
  difference-of-equals — a `rel=` band is **secretly absolute**, and a returned **exactly `0.0` passes**. The
  T20a/OI-3 `norm_cdf` defect (survival as `1−cdf`) was **re-introducible through this floor and survived all
  3069 tests** — in the very test whose docstring cited *"relative, not absolute — tranche 20a"* and whose
  next line wrote the absolute band by omission; against a true survival of `8.7e-32` the effective tolerance
  was `1e-12`, so `0.0` matched. Pin **`abs=0.0`** to get the relative band the rule requires (it took the
  survival site `0 → 8` killers suite-wide — 7 of them inside the primitive's own file — with the
  unmutated code still exact to `1e-11` relative at `3e-148`). **The blind
  condition is `rel·|x| < 1e-12`, not "x is a tail"** — the floor bites wherever the relative band it should
  give is tighter than the absolute floor it actually gives, which is a tail OR **a tight `rel` on a moderate
  value** (a `rel=1e-14` claim on a `1e-4` quantity is floored four orders looser than it reads — the band is
  blind to any error between `1e-18` and `1e-12`). **Audit mechanically, not by eye** (the F-7.1 two-parsers
  rule): a one-off plugin that wraps `approx` and flags every call whose expected can reach the floor without
  an explicit `abs` found **14 sites tree-wide, 6 hiding real relative error, 4 of those not tails** — two
  were test references pricing the wrong forward (now exact), the rest floating-point composition/cancellation
  carrying **measured** bands with the cause named, not one blanket loosening (that would be the §9
  oracle-trimming). Resolve **per site**; re-run the same plugin to confirm **zero blind sites** rather than
  asserting it. Not statically gateable — whether an expected falls below the floor is dynamic (§9's boundary)
  — so it is the mutation sweep's job plus this note. *(F-8.6, re-audit #8, its true domain found at the T73
  remediation: the §8 "characterise severity by sweeping the domain, not one sample" rule applied to a blind
  oracle. The OI-3 `norm_cdf` defect itself was **not** re-introducible — T20c's oracle fails 9 tests on the
  cancelling form; this is a harness-floor blindness beside it, not a reopening.)*
  **And a reference's regime error can hide as a convergence *plateau* rather than a value mismatch —
  so the convergence RATE is the detector a flat band misses.** Give each home-grown reference an
  explicit **validity regime** and assert the references agree only where both hold. *(T25: an EPE
  quadrature truncated above the distribution's mass for large `m/s` and returned ≈0 where the true
  EPE was ≈100 (Bachelier EPE → `m` as `m/s → ∞`); the CVA error then **plateaued at 3e-04 instead
  of converging**, and only the plateau — no single value — revealed it. Fourth "a reference is code
  too", and the first caught by the rate, not the value: a flat percentage band would have absorbed
  it as quadrature noise.)*
- **A pure refactor is proved by an exact-arithmetic identity, not always by bit-identity.** Bit-
  identity (the equivalent-mutant proof above, and the Black and HW extractions) is available only
  when the refactor *preserves the order* of the floating-point operations. When the refactor
  legitimately reorders them — as factoring one expression into a shape two consumers share must —
  the last digits move, and **demanding bit-identity would forbid the very reordering the design
  needs.** The purity proof then is the **exact-arithmetic algebraic identity** (the two expressions
  are provably the same quantity in ℝ) plus **agreement bounded to a few ULP** with the reordering
  named as the cause; the pre-existing oracle set staying green at its own tolerances is necessary
  but is *not* the proof, because a loose tolerance can hide a real change — the identity is. Claiming
  "bit-identical" when the ops were reordered is false; reporting the ULP gap with its cause is the
  honest substitute. *(T12(a): `ψ·(Pn(Tᵢ₋₁)·PrRatio·e^C − Pn(Tᵢ))` → `ψ·Pn(Tᵢ)·(m−1)` is one
  identity — `Pn(Tᵢ)·m = Pn(Tᵢ₋₁)·PrRatio·e^C` — reordering one division, so the JY leg moved rel
  1.6e-15, ~7 ULP, one division round-trip. Keeping bit-identity would have meant keeping JY's
  grouping, which is exactly what makes a second model impossible.)*
  **And bit-identity is a property of a MEASUREMENT, not of a committed TEST — even when the refactor
  genuinely is bit-identical.** When op order *is* preserved, the identity holds only *in the same
  interpreter*; committing the bit patterns as an equality (or an ULP-distance) assertion silently
  promotes an in-process measurement to a cross-platform claim, which §9's "transcendental results differ
  1–2 ULP across runtimes" forbids. Use bit-identity as the purity **proof**, in-process; a committed
  regression running on other machines is entitled to a **tolerance** and nothing more. **And for an
  accumulated transcendental SUM that tolerance is RELATIVE, not an ULP count** — ULP measures
  representable steps whose absolute size follows the exponent, so it is the wrong instrument for a sum of
  thousands of terms, and §9's "1–2 ULP" rule of thumb is for a *single* transcendental, not an
  accumulation. *(T49: the Gil-Pelaez inversion extracted at its second consumer (§6, rule-of-two —
  the alternative was a sixth argument breaking §7), bit-identical in-process at 360 doubles, committed
  first as equality then as ULP-distance — both failed CI, the second reading **25,475 ULP** apart while
  **3.5e-12 relative** — and finally as a 1e-9 relative tolerance against a measured 3.5e-12. The existing
  op-order clause above did not stop it, because this is a different failure: not a false bit-identity
  claim, but a true one committed as the wrong kind of test.)*

- **The STATISTICAL/STOCHASTIC-ORACLE TIER — the §4 extension `out_of_method` has held open since the XVA
  arc, opened for R5 (ruled by Bernardo, 2026-12-30; drafted by Cowork, `docs/arcs/R5_time_series_var.md`).**
  **A statistical/stochastic oracle is a named green only in a stated regime, and only below the existing
  four.** Where a quantity is a quantile or expectation of a simulated distribution with no closed form,
  cross-check, or requirement-identity, it may be anchored by (a) an **exact reduction** to a closed-form
  risk number in a degenerate regime (Gaussian VaR/ES) with a **convergence rate** approaching it (the T25
  detector) and a **companion** in the non-degenerate regime (T39); (b) a **coverage/backtest requirement**
  with a known null distribution (Kupiec/Christoffersen — a requirement oracle, §4); and, only where neither
  reaches, (c) a **twin-MC band with its resolution asserted** (T17) over a **step-wise-oracled procedure**
  (T18), the regime stated and its degradation measured (T66/T67). The order of preference extends to:
  closed form > cross-check > self-consistency > trusted mark > **reduction-with-rate > coverage-requirement
  > resolution-asserted twin-MC band**. A number anchored by (c) alone carries its regime and its band
  resolution in the suite, and the suite **states** what the band cannot resolve (the F-5.3 satisfied-clause
  trap). Nothing is anchored by a convergence *figure* — the rate and the band are measured, never read off
  a plot (§4 unchanged). It is an **extension, not a loosening**: three named kinds *below* the existing
  four, each bound by the project's own hardest rules. **R5.1 needs none of it** (parametric VaR/ES is a
  closed form), which is why opening the tier costs nothing until a tranche actually reaches for it.

These principles bind **Cowork's review as much as Code's build**: a formula "verified term-by-term"
against the same rendering the code used is not verified.

---

## 5. The stock — content, never authority

`_stock/` holds the whole previous tree, gitignored, **mined for CONTENT (what is true —
conventions, formulas, edge cases, reference values), never for STRUCTURE**, and never imported. A
stock file's organisation carries no authority here.

**The stock is content and regression; the held source is authority** — for *every* reader,
including whoever writes the oracle plan. Oracle anchors and formulas are read from the source, not
inferred from the stock's code, which may be a weaker or different object. *(Precedent: the T4
anchor was mistakenly taken as `ρ → 0` from the stock's first-order `yoy_convexity_adjustment`; the
source's eq 2.5.11 makes it `σr → 0`. Caught at the handoff by pre-registration.)* Each purified
piece earns its own oracle; an imported-but-unoracled convention is worse than an absent one.

**Our own `docs/` are not an authority either — the same rule, one level up.** A formula parked in a
spec, a `to_go_deeper` anchor, or a ruling is *content*, not the source: at build time it is
re-transcribed from the held source in two renderings (§4), never copied forward from our doc. A
number can be wrong in our doc exactly as it can be wrong in the stock, and a wrong anchor copied
forward launders the error into code. *(2026-11-08: the §1 ruling recorded the static KVA as
`h·ES(L◦)`; Crépey eq (25) is `(h/(1+h))·ES(L◦)` — a `pdftotext -layout` reflow split the fraction
across two lines, the exact §4 single-rendering hazard, caught before it reached `to_go_deeper` by
the dual rendering and by the printed requirement bound `0 ≤ KVA ≤ ES(L◦)`, which holds
unconditionally only for the fraction.)*

---

## 6. Simplicity — solve the real problem

- **Nothing speculative.** No hooks, config knobs or extension points for hypothetical futures.
- **No abstraction without two present consumers sharing a SHAPE, not a word.** A real leg and a
  year-on-year leg share the word "leg" and not the payoff — so they stay separate types, no base
  class. Rule-of-two triggers on a shared shape.
- **Compelled bundling is vocabulary, not abstraction.** Grouping cohesive fields to meet the limit
  (`Term`, `HullWhiteParams`, `RealLeg`) is required, not speculative — kept **concrete and frozen**,
  no polymorphism. Whether it generalises is decided at the second real consumer.
- **A carried-but-unread field is allowed only when constitutive of the instrument's identity /
  required for faithful representation** (and then it is exercised by the round-trip) — never
  "the pricer might read it later." The test is constitutive-of-identity, not does-the-pricer-read
  it. *(An indexation lag distinguishing two otherwise-identical linkers: carried. A publication
  lag the index name already implies: not.)*

---

## 7. Signatures, fields, conventions, references

- **Max 5 arguments per function and 5 fields per dataclass** (`verify.py fields`, ruff `PLR0913`).
  Over the limit is **un-bundled vocabulary**, never a reason to raise it: group into a frozen
  value object (`Money`, `Term`, `HullWhiteParams`, …). **Never suppress** (`# noqa` / `# type:
  ignore`) — fix the cause. The limit and its `PLR0913` gate bind **`src/`**; **test helpers use
  judgement** — a reference fixture's raw knobs need not be bundled, since a value object can hide the
  very inputs a test exists to show, and CI does not run `PLR0913` over `tests/`. An unwieldy test
  helper is still a smell; prefer an existing value object when the arguments genuinely *are* one.
  *(T26b: a pre-existing 6-arg reference helper in `tests/L3/test_jarrow_yildirim.py` is left as-is —
  a rule question Code raised, ruled src-only, not churned.)*
- **Cross-module conventions** (shared day counts, the time measure, discounting dimension) live in
  `docs/conventions_register.md` with a three-state Guard column — **guarded** (a test compares the
  modules), **per-module** (each tested, nothing asserts they agree), **owed** (no oracle). A shared
  convention with no structural guarantee needs a cross-module oracle; until it has one it is
  recorded, never folklore.
- **References.** Every provenance `source:` names a key in `docs/references.md`, and may cite only
  an `in-hand`/`worked-from` key. A work merely *referenced-by* a held source is not citable until
  obtained — no reference by inference. **Gated by `verify.py references` (tranche 26b):** a cited
  key must resolve to a citable status, a key cited by any module must be `worked-from` (the
  register's own vocabulary — *held and built/oracled against*), and a `worked-from` key must have a
  citer. The gate was floated here as *"proposed, not built, until the first drift makes it earn its
  place"* and **five** drifts earned it, none found by careful reading: two sources left `in-hand`
  after T25 built against them, `JAECKEL-2002` self-contradictory (header `in-hand`, body
  `worked-from`, 18 citers), `MCINERNEY-ZASTAWNIAK` `in-hand` with 10 citers and a body promising
  `worked-from` *"until T10 lands"* — sixteen tranches earlier — and `ACKLAM-2000` `in-hand` with its
  coefficients transcribed in `distributions.py`. Three were corrected by hand at T26's handoff and
  **the gate's first run caught the other two**, which is the argument for gating a discipline rather
  than restating it. It keys on the header status and the citations, never the prose body: a gate
  that parsed narrative could not be falsified.
- **No filename or local path of a held document appears in a tracked file — a held source is referred
  to by TITLE and AUTHOR only** (ruled by Bernardo in the build channel, 2026-12-02; the register
  records *what* is held and its status, §7 above, never *where the file sits*). A filename is a
  **provenance leak, not a citation**: it can reveal where a copy came from, what it was renamed to, and
  what else sits beside it — information the citation neither carries nor needs, and which drifted in
  only because a path is the convenient thing to paste (one shadow-library filename sat in
  `references.md` for 286 commits before it was caught). Title + author is the whole of what a reader or
  a gate needs to resolve a key. **Statically decidable, so gateable by §9's own boundary** (unlike the
  dynamic τ=1 degeneracy, rightly declined at T37) — and gated rather than left a habit, since a habit
  is what let it drift. **The gate's shape, measured not guessed** (a naive `.pdf` scan false-flags 13
  `norm.pdf(` density-function calls, and a gate needing an exemption list cannot fail — the §9 defect):
  (a) a **document extension** (`.pdf`/`.djvu`/`.epub`/…) in a **documentation file** (`*.md`/`*.bib`/
  `*.tex`/`*.txt`) is a filename — scoping by file type puts `norm.pdf(` out of range *by construction*,
  no list; (b) a quoted string containing `/` **and** a document extension, anywhere, catches a filename
  buried in a docstring without touching attribute access; (c) no home-directory path (`/Users/`,
  `/home/`) and no held-documents directory, in any tracked file. The accepted cost of (a)'s type-scope:
  a *bare* document filename with no path inside a `.py` docstring would slip — the right trade against
  an exemption list. The `.gitignore` source patterns stay (they keep the files out), and the §8
  `stock:` headers stay untouched: those name *code* ancestors, never documents. Wired per §9 (named
  here, invoked in `ci.yml`, agreeing under `verify.py gates`); built in the re-audit #11 remediation
  tranche, the clause and its enforcement landing together so the charter never states a gate that does
  not run. *(Code proposed the gate shape; ruled by Cowork 0508. The live tree was already scrubbed at
  `69298e0` — 16 locators across `references.md`, `references.bib` and five other docs reduced to "held
  locally, gitignored"; two cosmetic residues — a vestigial "Locator:" label and a dangling "Held at" —
  are tidied in the same tranche.)*
- **The public site is DEFAULT-DENY, and content-leak is a different axis from `locators` (tranche 98,
  ruled 0528).** The published docs root is an **allow-list** (`site_src/`, MkDocs `docs_dir`, asserted
  `!= "docs"` with no internal directory leaking into it): a page is public only because someone decided
  it should be, so taking MkDocs' default — which publishes all ~100 internal specs/audits/handoffs and
  *still builds green* — cannot happen silently. The boundary is **enforced in the deploy workflow,
  fail-closed, before publishing** — not only as a suite test — because the Pages deploy is a separate
  workflow from the merge gate, so the thing that actually exposes content must refuse to publish on a
  boundary violation. And a **GENERATED** public page carries a **no-source-content** assertion: the
  bibliography is generated from `references.md`'s identity lines only, and a test asserts the output
  contains **no mathematical notation at all** (19 kinds dropped, premise asserted the other way — the
  register must still be full of it). This is the leak `locators` cannot see: `references.md` carries
  **transcribed equations with their source equation numbers**, so publishing it verbatim would
  republish copyrighted mathematics *with an index back to the page* — a **content** leak where
  `locators` guards **names**. A blanket "no notation in any published prose" gate is **declined** — the
  Method page's methodology notation (`O(h²)`, `√N`, `price(product, model)`) is legitimate, so such a
  gate needs an exemption list and is the §9 can't-fail shape; the defense is the allow-list (bright-line,
  statically decidable) plus a per-generated-page no-content assertion, not a prose scanner.

---

## 8. Provenance, debt, cross-checks

- **Provenance header on every `src/` module:** `stock:` · `source:` · `oracle:` · `slice:`
  (`verify.py provenance`).
- **No debt is silenced silently.** Every suppression, shim, skip or load-bearing TODO goes in
  `OPEN.md` with a rationale and a re-open trigger, or it does not exist. CI invariant: suppressions
  − ledger entries = 0. Debt may never buy a green oracle. **A ledger entry's severity is characterised
  by sweeping the defect's domain, not from one measurement** — a single data point inherits its own
  domain, so "6.1e-06 relative, degrades in the tail" written from one sample understated OI-3's
  `norm_cdf` defect by five orders of magnitude (the old form returned *exactly 0.0* below `x ≈ −8.3`),
  and it sat understated for two tranches. The §4 domain rule applies to a debt's characterisation as
  much as to an oracle's. *(T20c closing OI-3.)*
- **Deferred external validation is tagged in the provenance header, and its presence is gated.** A
  `crosscheck: <library> <thing> — deferred …` line sits with `stock:`/`source:`/`oracle:`/`slice:`
  in the header (no `#`), so the optional QuantLib tier (later, dev-only, skippable — never in the
  reproducibility contract or a merge gate) is complete by construction, not from memory. A module
  **wants** one when it implements a numerical finance convention or model formula a known library
  independently implements — the model-dependent pricers, and the market-data constructions (curves,
  the fixing-series resolution); value types, dispatch and pure-data products do not.
  **Gated by presence, with explicit exemption** (the `fields-exempt` / `slow-test-exempt` pattern):
  every module under `market/`, `models/` and `engine/` carries either a real `crosscheck:` target
  or `crosscheck: none — <reason>`, enforced by the `provenance` gate, which already walks them — so
  a new module with neither fails CI and nothing drifts silently. *(OI-1, ruled then upgraded
  2026-11-01: form-only was ruled first, and T7 drifted the same hour — a new `market/` module with
  a real QuantLib target and no marker, which form-only could never have caught. Presence-with-
  exemption is the half that bites. The original "zero instances" reading was a grep for
  `# crosscheck:` — the `#` form the tree never used.)*

---

## 9. Gates, branches, flow

- **`verify.py`**: `acyclic` · `layers` · `fields` · `debt` · `version` · `provenance` ·
  `references` · `gates` · `conventions` · `audit_log` · `locators` · `slow` · `tests` (floored) ·
  `ruff` · `pyright`. CI runs ubuntu + windows, Python 3.12.
  The last two are **standalone** steps rather than `verify.py` subcommands, and tranche 42b
  extended the `gates` gate to require `ci.yml` to invoke them too — until then they could be
  deleted and nothing would notice, the §9 empty-gate defect one category wider. *pytest* is not
  named separately: it runs **through** `tests` and `slow`, so naming it would either fail (no
  direct step) or pass on the `pip install` line. And the list above must stay a **list** — a
  backticked word in prose inside it parses as a gate name, which is how the first draft of this
  very edit made the gate flag a gate that does not exist. Tolerance-based oracles are a hard rule
  (transcendental results differ 1–2 ULP across runtimes); the byte-identical statelessness check
  is same-process only.
  **The `tests` gate runs the layer suites in PARALLEL and `slow` never does (tranche 96).**
  `tests` invokes `pytest -n auto --dist loadfile` over `tests/L*`; `tests/tooling/` runs **serial**,
  because those tests read and write the repo tree and run git (the locators gate plants a seeded leak
  at a tracked path, the mutation sweep rewrites `src/` in place, the status generator writes `docs/`)
  and two workers doing that would interfere in a way that reads as a flake. `slow` stays serial by
  the isolation rule that follows — a reading taken under worker contention measures contention.
  **The suite staying green under parallel execution is the standing validation of §3's
  statelessness**, so a parallel-only failure is a hidden-state defect to *fix*, never one to
  serialise around (serialising to hide a shared-state bug is this section's oracle-trimming, one
  level over). `--dist loadfile` rather than the default `load` is **measured, not preferred**: `load`
  splits a module across workers and each re-pays its fixtures, which on `test_timer_option.py`'s ~20s
  first-passage fixture loses the race — ten cores give serial 223.1s, `load` 194.8s, `loadfile`
  169.5s. **And the ceiling is low by construction: that one file is 162s of the 223s critical path
  (70%)**, so `loadfile` sits within 5% of this suite's floor and no worker count goes below it. The
  remaining cost is that file's ledgered `slow-test-exempt` oracle, which stays — an oracle is not
  traded for the clock. **On CI's two-core runners the measured gain is `1.20x` (ubuntu) and `1.16x`
  (windows)** — `tests` 633s → 425s and 735s → 636s — **and those figures are PAIRED and CONTROLLED,
  which is the only way they mean anything.** Paired: the serial baseline is a re-run of the previous
  commit *in the same time window*, because CI's run-to-run spread across days is ~1.8x and a
  historical baseline therefore measures the calendar, not the change (eight historical serial
  samples ranged 349-635s on ubuntu while two parallel samples minutes apart agreed to 0.7%).
  Controlled: divided by the unchanged **`slow`** step as a per-run speed proxy — ubuntu's runners
  happened to be 1.25x faster during the parallel runs, so the raw 1.49x reading there is flattering
  and 1.20x is the real figure.
  **A before/after EFFECT SIZE on CI is measured PAIRED and CONTROLLED — a historical baseline measures
  the calendar, not the change (ruled 0521).** The §9 "CI is the measurement, not a local re-time" rule
  above governs a **threshold** question (*does this file exceed the ceiling on the slowest runner?*),
  where a real reading is required and a **local** one will not do — **but a single reading is not
  sufficient either: the noise is a per-file transient, so a threshold breach is CONFIRMED by a second
  reading before it becomes a verdict.** This clause first said a single noisy real reading *was* exactly
  right, which the measurement refuted: one reading gave **three false reds in five runs**, because the
  per-run median is stable (1.14x) while an individual file stalls independently — `hw_bermudan` at
  8.1/9.4/8.3 then **13.8**, `bivariate_normal` at **11.0s against 0.55s locally**. That is also why the
  **relative ceiling was declined**: normalising by a stable median leaves the stalling file's ratio spiking
  with its absolute time, so the ceiling would have had to sit above 1.94x median (~13.8s) — looser than the
  10s it replaced — and would then catch nothing. The threshold is unchanged; only confidence in the
  measurement improves, which is the opposite of trimming. *(T125, `verify.confirmed_over` /
  `readings_for`; OI-11. Ruled by Bernardo, who had ruled the relative ceiling and accepted the substitute
  on its refutation.)* An **effect-size** question (*how much faster did
  this make it?*) is different: CI's run-to-run spread *across* windows is ~1.8x (eight serial `tests`
  samples ranged 349–635s ubuntu) while two runs *within* one window agree to ~0.7%, so a before/after
  against a *previous* commit's number measures which day it ran, not the change — it reported T96 as
  windows **+5.5% slower** for a change that is **1.16x faster**, a sign error. So: **pair** it (re-run the
  baseline commit in the same window) and **control** it (normalise by an unchanged step as a per-run speed
  proxy), or do not quote an effect size. Threshold → one real reading; effect size → paired and
  controlled.
  **A separate CI JOB is a separate VM, so splitting a gate into its own job HONOURS the isolation
  rule rather than bending it (tranche 97).** The rule below forbids measuring `slow` *concurrently*
  with the suite or a type-checker because that reads contention. Concurrency on **one machine** is the
  hazard; a job boundary is a machine boundary, so `tests` and `slow` as parallel jobs each get a
  runner to themselves — strictly better isolation than one job where `slow` ran immediately after a
  ten-worker suite on the same box. CI wall-clock is `max(job)`, not the sum, so this is also where the
  wall-clock lever lives: 827s → 535s measured (13.8 → 8.9 min) for +9% runner-time, free on a public
  repo. What may **not** be split this way is `tests` itself *by layer*, because then no single job sees
  the whole collection and the floor rule has nothing to stand on; the floor stays inside one `tests`
  job over the full `--collect-only` count.
  **The PR tier and the `main` tier are a RULED CONTRACT, not drift (tranche 97, Bernardo, his section).**
  Waiting on CI was costing more than developing, and no topology change holds a PR under ~5 min while
  `test_timer_option.py` is ~70% of the `tests` job (318–540s ubuntu alone, ~1.7x run-to-run). So a **pull
  request** runs the fast tier — ubuntu only, `verify.py tests --fast` (skips that one named heavy file,
  tied to OI-9's first-passage exemption, and does **not** assert the floor), and no `slow` — ~109s measured
  (re-audit #12); a
  **push to `main`** runs the full contract — both OS, every file, the floor, and `slow`. **No oracle is
  lost, only moved: the full suite still gates `main`, so the PR tier is developer feedback and the merge
  is the contract (§10).** The trade is explicit and accepted — a break in that one pricer, a timing
  regression, or a Windows-only failure surfaces on `main`, not on the PR: pause, branch, fix. The skip is
  **one named file tied to an existing ledger entry**, deliberately not a list — an exemption list is the
  §9 can't-fail shape. **And the required status check must track the job names:** the job-split renamed
  `verify (ubuntu-latest)` out of existence and `main` protection silently required a context that no
  longer reported — the gates ran while the thing enforcing them required nothing, §9's can't-fail defect
  committed against the *enforcement* layer. Fixed with a single `verify` aggregator job that `main`
  protection requires, checking each gate job's result under `if: always()` so a *by-design* `slow` skip on
  a PR still passes while a real failure does not. *(Found by Bernardo from the symptom — the enforcement
  layer is as subject to the can't-fail rule as a gate is.)*
  **A timing gate's reading is only valid when measured in isolation** — running
  `slow` concurrently with the full suite or a type-checker reports contention, not run time (T19: a
  backgrounded gate under load read 690s against a true 1.75s, a 400× artefact). And its headroom is
  not bankable: re-time a file after adding oracles rather than assume the margin (T19: six oracles
  added to the Bermudan file without re-timing produced a real Windows `slow` failure). **And for a
  numerically-heavy file, a LOCAL re-time is not the measurement — CI is.** The slow budget is sized for
  the CI runners, which are slower and vary between ubuntu and windows; a comfortable local reading is not
  evidence the gate passes there. Twice this arc a file was reported green on a local re-time and failed
  `slow` on *both* CI runners (T42: a Windows failure at 10.6s/10.0s against a local pass; T44a: 18.3s
  Linux / 10.1s Windows against **5.3s local**). So for a file with real numerical cost, the CI run —
  both runners — is the reading; "re-timed locally" is not sufficient to call it green. **When a file
  cannot meet the `slow` ceiling without trading the oracle for the stopwatch, the honest move is a ledgered
  exemption, not gaming the gate.** The reductions that avoid an exemption must be **lossless** (memoise a
  repeated pricer, drop a redundant assertion a stronger one implies, split a file along a *real* subject
  seam) — but **trimming the oracle's own domain to beat the clock is the timing gate shrinking an oracle's
  power** (§4 "contain the failure in its domain"): the region sweep that costs the seconds is exactly what
  caught a 16-tranche defect, so cutting it to pass `slow` would satisfy one gate by gutting another.
  Decline that and the over-splitting of files to fit a clock; take the `slow-test-exempt` with an `OPEN.md`
  ledger entry carrying its measurement and a **named removal trigger** (a real optimisation that retires
  it). An honest exemption beats a gamed green. *(OI-5, T50: the OI-4 oracle's region sweep held at ~11s
  Windows after every lossless reduction (5.9→2.8s local); the exemption's removal trigger is sharing one
  `φ(u)` across a maturity's strikes in `gil_pelaez_probabilities` — a 4–10× smile speedup in production,
  not only the test, raised as its own unit rather than smuggled into a correctness fix.)* **The floor
  gate's own discovery must be total** — the `tests` floor counts only the directories it enumerates,
  so a test directory it does not discover runs *unfloored* and escapes the floor silently; discovery
  enumerates every test dir, not a fixed `tests/L*` set (layer dirs first, so the lowest layer still
  fails fast). *(T26b: a new `tests/tooling/` ran green under plain pytest but outside the floor, which
  read 902 against a floor of 911 while the suite was green — §4's "contain the failure in its domain"
  applied to the gate that enforces every other gate's floor, and visible only because that tranche
  added the first test there; a tranche adding none would have left the directory unfloored forever.)*
  **A gate named here is not live until `ci.yml` invokes it — listing it in the charter is not running
  it.** A gate that CI never calls cannot fail, which is the same empty-gate defect one level up from the
  §9 "a gate that can't fail" rule: it degrades to a lint someone must remember to run by hand, exactly
  the *guarded*-vs-*folklore* line §7 draws for conventions. So the charter's gate list and `ci.yml` must
  agree, and the agreement is itself checked by **`verify.py gates`** — listed here and invoked in
  `ci.yml`, so it covers itself — which rejects a gate named-but-never-invoked (T38's defect),
  invoked-but-never-named, and the shape a set comparison misses: a name both sides agree on that
  `verify.py` does not implement. *(The clause as first ruled ended "the agreement is itself checked"
  while nothing checked it — a charter asserting a practice that did not exist, the very defect it names;
  Code built the gate rather than soften the wording, since the violation is statically decidable and so
  gateable by §9's own boundary. The clause and its enforcement landed in one merge, so the charter never
  shipped the false practice.)* *(T38: `verify.py references`, built at T26b and celebrated
  in §7 as "the gate's first run caught the other two", was wired only locally and **never in CI** — it
  caught `OKANE-2008` at `in-hand` only because Code ran `verify.py all` by hand. Twelve tranches a cited
  key could have merged green. Now in `ci.yml`; the §7 boast was true of a local run, not a CI run, until
  here.)*
- **Periodic whole-tree re-audit — every 11 tranches, and at each arc close. It is also the TRACK SWITCH
  (§1's two-track rule, ruled 2026-11-26):** since the re-audit already assesses the whole tree at each arc
  close, its (4) charter pass also picks the next track — default a swing (literature ⇄ structural), free to
  repeat a track when the coverage map (`docs/STATUS.md`) says one side is starving — and regenerates the
  live status page. The gates above run on
  every push and catch *structural* drift (layering, fields, debt balance, provenance), so the
  re-audit targets only what they cannot: **(1) oracle power** — a full-tree mutation sweep, because
  mutation is per-tranche and never re-run, so an oracle strong at T4 can be silently weakened by a
  later refactor (the project's signature defect, applied to history). **A whole-sweep "zero survivors"
  is meaningless without the applied count beside it — a mutant that did not apply is not a mutant that
  died, at sweep scale.** The per-mutant form of this (PATTERN-NOT-FOUND is not a kill) is old; the
  aggregate form is the dangerous one, because the sweep runs *unattended* and a run where every mutant
  errored (a missing `pytest-timeout`, a stale line map) reports a clean `0` that ends the re-audit
  declaring the tree sound when nothing ran. So the sweep reports **applied/killed/survived**, and a `0`
  survivors is read only against a *full* applied count. *(Re-audit #4: the first proactive sweep printed
  "survivors: 0" from 21 runs that had every one errored on the command line; caught only because each row
  said "error" not "killed" — the §4 "contain the failure in its domain" rule applied to the audit's own
  instrument.)* **And the applied count can be FULL and the verdict still false if the interpreter ran
  stale bytecode — so the sweep must also ensure the mutated code is the code that RAN.** A mutation
  written within one filesystem mtime tick leaves the `.pyc`'s (mtime, size) unchanged, so CPython
  declines to recompile and the run tests the *original* source while printing a confident verdict for the
  mutant; the applied-count guard is blind to it because the mutation *did* reach the source. Invalidate
  the bytecode cache per mutant. This is the dangerous direction — a false *"killed"*, which hides a hole
  exactly as a false green does. *(T46: a first sweep read 26/27 killed; clearing caches per mutant flipped
  three verdicts (M25–M27, survived→killed) to applied 27/27, killed 26, survived 1 — the applied count was
  correct throughout and could not have caught it.)* **And when the mutation set is itself GENERATED, the
  guard moves one level further out: a generated set asserts `generated == enumerated` before its verdict
  is read.** The applied-count guard (above) sees only mutants that were *produced*; it is blind to a
  mutant the generator silently *failed to produce*, so a generator that under-enumerates reports a clean
  sweep over fewer sites than exist and the missing sites read as "swept" — re-audit #4's clean-sheet shape,
  in the generator rather than the runner. The defence is a known enumeration to compare against: list the
  sites independently (the tree walk the generator claims to cover) and assert the generated set equals it
  before trusting any kill. *(F-12.9, re-audit #12: the invariant-6 generator's trailing-colon filter
  dropped every *comprehension* guard — 8 of 36 sites, and exactly the credit/swap premium-schedule guards
  where the tenth degenerate-fixture shape bit all three times; a "36/36 killed" would have been a clean
  sheet over 28. Caught by generated-vs-enumerated, not by the applied count. Wired into the instrument, so
  it is code not memory.)* **And the sweep is now a COMMITTED INSTRUMENT —
  `tests/tooling/mutation_sweep.py` — so these clauses are code rather than things to remember.** Five
  re-audits of ad-hoc scripts rewritten from scratch made it the one part of the method with no provenance,
  and it re-introduced the same tooling bugs twice; the engine encodes positional addressing (identical
  lines are separate sites), per-mutant bytecode invalidation, a **verified baseline** (tests that are
  already red make every mutant look killed), and an **ERRORED verdict that is never a kill** — pytest exit
  1 means killed, while 2-5 mean the run returned no verdict, which is re-audit #4's false clean sheet
  exactly. `is_clean` is false unless every mutation applied, nothing survived and nothing errored, so
  "survivors: 0" from a run that never ran is not expressible. **The sweep also returns the
  per-mutant failing-test set, so the standing single-killer re-run reads its counts from the
  instrument** — inheriting the verified baseline and the `finally` restore — rather than from a loop
  hand-rolled beside it, which for five re-audits inherited none of the guards and once measured
  against a baseline a timeout had corrupted mid-mutation. The general lesson is sharper than "the
  instrument had a gap": **an obligation that is standing but uninstrumented will be re-implemented
  until it fails.** Counting is a **separate mode**, because the verdict run carries `-x` and stops
  at the first failure, so counting from it would report *every* kill as a single-killer — a
  false-positive machine, the mirror of the false clean sheet; and a verdict-only result therefore
  **refuses** the single-killer question instead of answering "none", since an empty answer would
  read as "none found" where the truth is "nobody looked". *(F-7.3, T65. The `-x` incompatibility was
  caught by the instrument's own known-answer tests while the fix was being written, which is the
  second time those tests have found a defect in the thing they test.)* **It is the engine, never the audit:**
  *which* mutations to apply stays the re-audit's judgement — where a transcription error lands, which
  blind spot to probe — because a tool choosing its own would sweep where it is easy rather than where the
  failure lives, which is the can't-fail gate wearing an instrument's clothes. *(T52. The ERRORED clause
  was found by the instrument's own known-answer test, which is the argument for having built it: the
  applied-count guard cannot see that shape, because those mutations do reach the source.)*
  **A drifted discipline is gated
  (§7's references precedent) only when its violation is STATICALLY decidable; when the violation is a
  dynamic/semantic property — *is this accrual load-bearing in the path the fixture exercises?* — no CI
  gate can see it and it stays the mutation sweep's job.** The references discipline was static (header
  status + citations, T26b); the `τ=1` fixture degeneracy is not — a static gate for it is a *can't-fail*
  gate, the project's own named defect. *(T37 built both candidates: a textual scan false-flagged
  `capfloor` (killed by two tests), and a behavioural gate instrumenting `periods()` flagged 7 of 14
  modules with zero real holes — four have no accrual multiplication in their subject code at all. A gate
  needing a 7-of-14 exemption list cannot fail, so the guard was declined to `to_go_deeper` and the
  periodic sweep + §4's assert-the-non-degeneracy premise stand as the backstop — which is exactly what
  caught `τ=1`'s three instances F-1.2/F-3.1/F-3.2.)* **Full-tree means the oldest
  tranches, not the arc just built** — re-audit #1's one hole (F-1.2, T3's linker accrual, dropped
  `ψ` invisible because every fixture was `τ=1`) lived in the *oldest* instrument and was found only
  when the sweep was extended past the recent arc it was first scoped to: the signature defect
  committed against the audit itself. The text already said "full-tree"; the first run under-applied
  it, so this is the precedent, not a new rule. **The sweep also flags any load-bearing mutation killed
  by a single test** — a *single-point-of-failure oracle*, where a later **test** deletion silently
  reopens the hole with the suite still green (the signature defect one level down, in the test suite's
  own domain). These are the re-audit's highest-value re-run targets, and an oracle guarding a
  *previously-shipped* hole especially wants a second independent killer. The periodic re-audit is the
  systemic backstop — a deleted killer resurfaces at the next sweep — so recording them is the floor;
  hardening the thinnest is the ceiling. *(Re-audit #2: F-1.2's dropped-`ψ` dies only to T23's
  non-unit-`ψ` test, T26's numéraire divisor only to Leg B; both recorded, and F-1.2 — an already-made
  mistake — given a second independent killer.)* **(2) cross-tranche consistency
  and duplication** — "owed"/"per-module" conventions that never got their guard, duplicated value
  objects, a rule-of-two abstraction overdue at its second consumer; **(3) register accuracy** —
  `to_go_deeper`, `OPEN.md`, `references.md`, the arc plans still describing reality; **(4) charter
  staleness** — a clause now stale or in tension (it has happened). **(1) and (3) are not separate
  passes — they inform each other.** Honestly re-deriving a register row *is* an oracle-power probe:
  to establish what a convention row actually claims you mutate the convention and watch who notices.
  Re-audit #1's second hole — a 41% `capfloor` mispricing the suite could not catch — was found in the
  *register* pass, not the mutation pass, while re-deriving the invariant-6 row. So run the register
  and oracle-power passes together. *(T24: flipping the historical-flow boundary `>`→`>=` while
  re-deriving C10 gave three survivors — two proved equivalent, an expired Hull-White caplet being
  exactly 0, one the real `capfloor` hole where an already-paid period's payoff is determined.)* Run
  with **independence** (§4's spirit): the reviewer is not the surface that built the code — the `analysis/` read-only-copy +
  `AUDIT_FINDINGS.md` pattern pointed at current `main`. Findings are ruled by Cowork and become
  tranches or `to_go_deeper`/`OPEN` entries; the cadence is tracked in `docs/audit_log.md` (last
  re-audit: version + tranche) so the trigger is mechanical, not remembered. First run at the Jäckel
  arc close. *(Cadence 11 set by Bernardo, 2026-11-07; Bernardo owns §9 and may veto.)*
- **One branch per tranche** (`tranche/<NN>-<slug>`), commit sequence `test (RED) → feat (GREEN) →
  docs → chore(release)`. One version bump + one `CHANGELOG.md` entry per tranche; CI asserts
  `__version__` matches the top entry.
- **The merge method is not legislated here.** The draft said *"land by squash-and-merge, the only
  GitHub merge that leaves `main` both linear and Verified"* — but **every PR to date (#1–#5) landed
  as a merge commit**, so the clause described a practice the repo does not follow, and a charter
  stating a false practice is worse than one that is silent. The signed-and-linear argument is a
  migration-era concern Bernardo has explicitly set aside as not worth the attention, and nothing
  about it is broken: the RED→GREEN sequence is preserved either way, on `main` under a merge commit
  and on `refs/pull/<N>/head` under a squash. If it ever matters, it becomes law then, from a
  ruling — not from a doc describing an aspiration.
- **Review before merge.** Nothing merges until the pre-merge pass is in.
- **A re-audit's artifacts land like a tranche — a branch and a draft PR, reviewed before merge.** Its
  findings, rulings and any charter edit are exactly the substantive artifacts review exists for, so the
  §10 draft-PR mechanism applies to them as it does to a build. **The silence here is what caused the
  drift:** #10 and #12 landed via PRs, **#13 went direct to `main`**, nothing said which was law, and the
  next re-audit followed the looser precedent by reflex before checking. *(Ruled operationally by Cowork
  0614 and in practice at #146/#147; the clause ratified by Bernardo, §9 being his.)*

---

## 10. Code ↔ Cowork

**Cowork decides. Code verifies and builds.** Ruled by Bernardo, 2026-11-01, replacing the earlier
"Code leads the build" split — two surfaces each proposing a design produced competing judgement on
the same question, which is overhead, not review.

**Cowork owns the decisions**: what the next unit is, the target, the pieces, the layer, the
vocabulary, and above all **the oracle choice**. It has the external reach (sources, documents).
**Code owns execution**: the code, the tests, git, and **verification by execution** — Cowork cannot
run the suite and never marks anything passing.

The boundary that matters, because it is the one thing that is *not* a decision: **Code reports what
execution shows, including when a Cowork claim does not hold.** A number that fails, a gate that
rejects, a markers-exist claim with zero instances — those are findings, and reporting them is
Code's job, not a competing opinion. Code then **asks Cowork to rule**, and does not rule itself.
*(Precedent: three claims in the T1–T6 checkpoint did not survive execution. Correcting the record
was right; deciding what to do about §8's empty crosscheck mechanism was not Code's call, so it
became `OPEN.md` OI-1 for Cowork to rule.)*

So Code does **not** propose the tranche, rule a design question, or recommend the next unit.

**The next unit is decided in the Cowork conversation and read from `docs/` — never asked of Bernardo
in the build channel.** Cowork keeps the tranche queue explicit (an *arc plan* in `docs/` names the
sequence, e.g. `jaeckel_completion_arc.md`'s T19→T22), so after a merge the next unit is *already
decided*: Code reads the queue and proceeds on the normal handoff rhythm. **Code does not end a report
with "what's next?" or "the next unit is Bernardo's call"** — that pushes a design decision onto the
one person the two-surface split exists to spare it. When the queue empties at an **arc boundary**, the
next direction is settled *here* (Bernardo's interest + Cowork's spec) and written to the queue, not
raised in the build channel. Bernardo's only inputs to a tranche are the two "cowork is done" handoffs
and the merge; he is never asked to make the same decision in both conversations. *(Ruled by Cowork,
2026-11-06, to remove double decision-making; Bernardo owns §10 and may veto.)* **"Read the queue"
settles the direction, not the spec — step 1 is unchanged: Cowork still writes the per-tranche spec to
`docs/` before the build.** The arc plan's one-line queue entry names the unit; it is not the spec. If
the merge lands before Cowork has written the next spec, Code waits for it (or, if it proceeds against
the arc-plan design to avoid stalling, raises *every* judgement call as an `Ask:` rather than settling
one — the T20a fallback, which worked but is not the intended flow). *(T20a built with no spec written
— Cowork's miss; the handoff should carry the spec.)* **And a spec's cited anchor is verified to
exist before handoff** — read-before-asserting (§5) applies to our own tree, not only to sources: a
spec may name a prior tranche's capability as confidently as it names a number, and be as wrong.
*(T22 named "Black's analytic Greeks (T9)" as its anchor; T9 built the vol surface, no Greeks existed
— a one-line grep before the ruling would have caught it. The build-raises-it loop did catch it, so
this is a cheap guard, not a new gate.)* **It binds a spec's REUSE anchors, not only a named prior
capability, and the grep is COWORK's at step 1 — the build-catch is the backstop, not the front line.**
It bit **twice running** in the CSA arc, both caught at build because Cowork did not grep at spec-time:
**T54** named `nominal_bootstrap.py` as a thing to *extend* when the OIS half *is* it verbatim (an anchor
that exists and is **not what the spec assumes** — the subtler failure), and **T55** named "the existing
swap pricer" when the tree has never had a vanilla IRS (an anchor that **does not exist** — the T22
classic). Two consecutive specs asserting reuse Cowork had not verified: so Cowork greps every reuse anchor
a spec names before handoff, which is where this clause already puts it.

The prompt channel is `.cowork/thread.md` (append-only, one `Ask:` per entry, pointers not pastes);
durable state goes to `docs/`, never only the thread.

**The tranche sequence, and the one rule that keeps it from breaking.** Bernardo is the only one who
merges, and **he merges when Code says to, never when Cowork finishes.**

| # | who | what |
|---|---|---|
| 1 | **Cowork** | decide the unit: target, pieces, layer, and the oracle. Writes it to `docs/`. |
| 2 | **Bernardo** | "cowork is done" |
| 3 | **Code** | build RED → GREEN against that decision, stamp, open the PR **as a DRAFT**. Raise findings as `Ask:`s — never a counter-proposal. |
| 4 | **Cowork** | review the built PR; rule any finding Code raised. |
| 5 | **Bernardo** | "cowork is done" |
| 6 | **Code** | commit whatever Cowork wrote to disk, re-run the gates, confirm CI, **then mark the PR ready — and that readiness IS the "merge now" signal**. |
| 7 | **Bernardo** | merge. |

Step 6 is why the merge cannot be step 5. **Cowork writes files but does not commit them** — Code
owns git — so a merge triggered by "Cowork finished" lands a PR without Cowork's own artifacts.
*(Precedent: PR #7 merged three minutes before Cowork's checkpoint entry, stranding a ratified
charter edit and a checkpoint record on a merged branch and costing PR #8 to recover. PR #6 was the
same shape, caught only because Code said "wait" in time.)*

**Cowork's artifacts are committed under a `docs:` message that names them, staged by path — never
`git add -A`, and never swept into a `test(...)` or `feat(...)` commit.** A charter or ruling edit
riding inside a test commit is invisible in the log, which is how Code once *enforced a §10 ruling it
had committed blind and never read*, violating it twice in the same session. So Code reads every file
Cowork wrote before committing it, and stages it by name. *(T19's results doc and the 2026-11-06 §10
queue ruling were both misfiled by `git add -A` into unrelated commits; T20a's handoff staged four
paths by name and fixed it.)*

**The PR opens as a draft, and that is what makes the order self-enforcing.** A line in a message is
a weak brake — **PRs #7, #14, #15 and #16** merged ahead of review because "merge" is the obvious
thing to do with a green PR (#6 was the same shape, caught only because Code said "wait" in time). GitHub will not merge a draft, so opening as a draft (step 3) and marking ready only
at step 6 turns "merge when Code says, never when Cowork finishes" from a request into a mechanism
the tooling enforces: the ready flag is a thing only Code sets, and it is the same event as "merge
now." One extra flag for Code, nothing for anyone else. *(Ruled by Cowork, 2026-11-03, PR #17 the
first draft; adopted because it implements §10's existing step-6-before-step-7 law rather than
changing who does what — Bernardo owns §10 and may veto.)*

Steps 1 and 4 are both real passes, not one split in two: step 1 sets the oracle before a line is
written (it is where T6's identifiability oracle was decided), while step 4 reviews what was
actually built, is where a checkpoint gets written, and is where **the tranche's journal beat is
appended** — FP-1's capture discipline for the Substack series (`_substack/pipeline.md` §3), tied to
this step precisely because it is the one that always happens, after the journal once fell twenty
tranches behind. (The journal is gitignored; this is a plain append, not a committed artifact.)
Either may be skipped by Bernardo's call; the step-6-before-step-7 order may not.

**A message's closing block carries only what is live THIS turn — the sibling of the "what's next?" ban
(ruled by Cowork 0519; Bernardo found it, Code fixed its side first).** The existing clause forbids pushing
a *decision* onto Bernardo; this forbids pushing a *wasted surface-switch* onto him. The failure: a message
closes with a four-link roadmap whose **last** clause — the one the eye lands on — contains a trigger
phrase (`check the thread`, `cowork is done`, `merge PR #N`) describing a *future* step, so Bernardo's habit
fires on an action that is not live and he switches surface for nothing (the ball was with Code or a
running CI job the whole time). So: a trigger phrase appears **only** for an action live *now*, never
inside a sentence about a future tranche; when the live owner is Code or a running job, the message says so
in those words (*"nothing for you, nothing for Cowork"*); and when the ball is with the other surface, the
message **names the entry number** to answer, since neither Bernardo nor the reader can see the thread's
state from the message and so cannot tell a live handoff from a stale one. Binds **both** surfaces'
closings, Cowork's to Bernardo included. Checkable by reading a transcript, not statically gateable — a
working discipline with §10 precedent, not a CI gate.
