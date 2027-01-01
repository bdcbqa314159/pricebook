# T128 — R5.1: the P&L distribution + parametric VaR / ES (the closed-form anchor first)

**Arc:** R5 (time-series / VaR — the statistical-oracle tier, the last structural column). **Queue head**
per `docs/arcs/R5_time_series_var.md`. **This tranche needs NONE of the new §4 tier** — parametric VaR/ES
is a closed form and the simulated distribution reduces to it, so R5.1 is anchored the ordinary way
(reduction-with-rate, the existing gate). Opening the tier cost nothing; R5.1 proves it.

## The unit

Two pieces and the reduction that ties them:

1. **Parametric (Gaussian) VaR and ES as closed forms** — the risk measures of a book whose one-horizon
   P&L is taken normal, `L ~ N(μ, σ²)`. VaR_α is the α-quantile of the loss; ES_α is the tail mean beyond
   it. Closed forms in `Φ⁻¹` and `φ`.
2. **The simulated P&L distribution of a book over a horizon** — draw N market scenarios, reprice the book
   under each (reusing R3's shocked-snapshot machinery), and read the **empirical α-quantile** (simulated
   VaR) and the **tail mean** (simulated ES) off the P&L sample.

The **reduction** is the spine: when the scenarios are drawn from the very normal the parametric form
assumes, the simulated VaR/ES must converge to the parametric closed form.

**Layer: L5 (risk & capital).** Risk measures on the book's P&L, over the engine and the Priceable
protocol — the same layer as CVA/scenario. New vocabulary (`value_at_risk` / risk-measure module); the tree
has no `VaR`/`quantile`/risk-measure surface yet (grepped — `risk/*.py` has none), so this introduces it.

## Pieces and REUSE (anchors grepped at spec time, §10)

- **`foundation.distributions.inverse_norm_cdf`** (Φ⁻¹, built T20a) and **`.norm_pdf`** (φ) — the parametric
  VaR and ES closed forms are built from these. **Both verified present** (`foundation/distributions.py`).
  *Correction to the arc plan:* the parametric **ES** does **not** reuse `normal_positive_part` / the CVA
  functional — that is `E[(m+sZ)⁺]`, a positive part truncated at **zero**, whereas ES is a tail mean
  conditioned on exceeding a **quantile** (`E[L | L ≥ VaR_α]`). Different partial expectations; the arc
  plan's "reuse the ES positive-part functional" was imprecise and is not a reuse anchor here. ES is its
  own closed form in φ and Φ⁻¹.
- **`risk.scenario`** — `Scenario`, `shocked_request`, `scenario_pnl` (R3). **Verified present.** The
  simulated P&L distribution is N draws through this path; R5.1 adds the *distribution over many scenarios*,
  not a new reprice.
- **`foundation.mc_estimator.MonteCarloEstimate`** — **verified present.** The simulated VaR is an MC
  estimate and carries its simulation error (§3.7; the R5 premise-4 extension). A quantile's SE is an
  order-statistic variance, its own object — the spec states the *obligation* (the estimate carries its
  error), not the form.
- **R1 `Position` / `PricingRequest` / `MtMReport`** — the book whose P&L is distributed. Verified present
  (R1 built).

## The oracle — OBLIGATION, not form (§4)

The build transcribes the closed forms and **measures** the reduction; it does not bend to a pre-committed
shape. What must be pinned:

1. **PRIMARY — the reduction, at a RATE (the existing §4 gate, no tier needed).** Draw the P&L from the
   exact normal the parametric form assumes; the simulated VaR and ES must **converge to the parametric
   closed form at the established MC rate** (≈ O(1/√N) — the tree's existing MC standard error, *not* a new
   PAGES result; see Source). Assert the **rate** (the T25 detector), not a fixed band — a band wide enough
   for small N absorbs a real defect.
2. **COMPANION — non-degenerate in exactly what the reduction zeroes (T39).** The Gaussian limit kills the
   **tail fatness**, so the companion draws a **heavy-tailed** P&L (e.g. Student-t at low dof) where the
   simulated VaR/ES must **diverge from the Gaussian parametric form in the direction the tail dictates**
   (fatter tail ⇒ larger VaR and a larger ES/VaR gap). Without this, a no-op "parametric == simulated"
   passes vacuously. State the direction as the obligation; the build measures the magnitude.
3. **REQUIREMENT oracles (derived from the finance, survive a transcription error).**
   - **ES_α ≥ VaR_α** for any loss distribution (coherence / the definition) — at every α, both parametric
     and simulated.
   - **σ → 0 reduction:** parametric VaR and ES → −μ (a deterministic P&L has no tail) — the exact
     degenerate anchor; needs the companion above so it is not vacuous.
   - **Monotonicity in α** (both rise as α → 1).
4. **The SCALE-INVARIANCE trap — an absolute-level oracle is MANDATORY here (T43).** VaR and ES are
   **positively homogeneous** (`ρ(λL) = λρ(L)`), and homogeneity, ES≥VaR ordering, and α-monotonicity are
   **all scale-invariant** — a whole oracle set that pins the *shape* and is silent on the *level*, so a
   uniform rescaling of the P&L survives them together. Add **one oracle asserting an absolute magnitude**:
   the parametric VaR at a named (μ, σ, α) against an independent pointwise transcription of
   `−(μ + σ·Φ⁻¹(1−α))` (or whatever form the build measures), so the level is pinned, not just the shape.

## Standing R5 premises (from the arc plan) that bind this fixture

- **The P&L distribution must be NON-DEGENERATE** — a real spread with a real tail, and a book genuinely
  sensitive to the factors drawn. A driftless/symmetric degenerate draw would hide the sign (the
  degenerate-fixture family, cf. T29's distributional symmetry). Assert the spread and the tail as premises.
- **The reduction's companion is non-degenerate in the tail specifically** (restated from oracle 2 — it is
  the T39 "companion exercises what the reduction zeroes" rule).
- **The simulated estimate carries its error** (§3.7) — the reduction's rate is read against that SE, not a
  guessed band.

## Source

- **`CREPEY-2026`** (`worked-from`) — ch VIII, the risk-measure definitions (VaR, ES as its coherent
  companion). The VaR/ES *definitions* are oracle-able closed forms (the `out_of_method` honest boundary);
  only the chapter's MC/ML *case-study numbers* are out of method, and R5.1 touches none of those.
  Transcribe the parametric closed forms dual-rendering (§4), pointwise + the requirement oracles.
- **`PAGES-2018` — do NOT flip to `worked-from` unless R5.1 genuinely transcribes a result from it.** The
  arc plan said PAGES flips here "for the convergence-rate language", but R5.1's rate is the tree's
  **existing** MC standard error (Jäckel arc / `MonteCarloEstimate`), not a new PAGES theorem — so forcing a
  citation would be reference-by-inference (§7, the reverse drift). It stays `in-hand` and flips at the
  first tranche that actually builds against a specific PAGES result (likely R5.3, importance sampling).
  *(Flagged so the build does not cite it reflexively.)*

## What R5.1 does NOT do

Historical VaR and the **backtest** (Kupiec/Christoffersen) are **R5.2** — and the backtesting source is
still open (the arc plan's deferred question). Importance sampling is R5.3. The genuine §4-tier (c) case
(a twin-MC band where no reduction reaches) is R5.4, only if a target pulls it. R5.1 is the closed-form
floor the rest of the arc builds on.
