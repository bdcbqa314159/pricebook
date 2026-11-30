# T91 — R2.3: greeks of a Monte-Carlo estimate (the FD framework over an MC engine)

**Cowork spec, 2026-12-01.** R2.1/R2.2 built the FD greek framework and the analytic set — the exact
targets — on engines that return an *exact* `PricingResult`. R2.3 is the structural-track step that was
always the point of building the analytic set first: make `finite_difference_greek` work over an engine
whose price is itself a **Monte-Carlo estimate**, so a greek comes back as `value ± SE`, and anchor it
by convergence to the analytic greek the R2.2 set now provides.

**Register correction (ruled 0492, after build).** An earlier draft of this spec pre-authorised flipping
`PAGES-2018` to `worked-from` here. That was a Cowork error — a spec may **not** pre-grant a register
flip; `worked-from` is earned at build by actually reading and building against the source (§7, §4's
obligation-not-form on the reference axis). T91 is **not** built from PAGES: the read-a-SE-as-a-
confidence-interval step is textbook CLT already owned by `foundation.mc_estimator`, and the real sources
are §3.7, §4's T17 clause, and JÄCKEL ch 11 (§11.3 CRN, §11.5 the Lipschitz-bounded pathwise limit).
**`PAGES-2018` stays `in-hand`**; it flips only when a tranche reads it and builds against it.

This is where the R1-deferred **config-aware-dispatch / real-MC-band** question lands. It resolves in the
spec (see §"The config question, ruled"), so no decision is stranded for build.

## Target
- `finite_difference_greek` (R2.1), handed an **MC-priced** priceable, returns a greek as a
  `MonteCarloEstimate` (mean, standard error, n) — not a bare float — because a greek of an estimate *is*
  `value ± SE` (§3.7, the T17 correctness point: the SE must come from the **same paths** as the greek).
- **Common random numbers** across the `±h` reprices: the bumped and base prices share one seed, so the
  difference is low-variance rather than two independent noisy prices subtracted (JÄCKEL §11.3 / T19 — CRN
  is variance-*reduced*, not noise-free, so the band is `k·SE_differenced`, SE measured from the paired
  paths).
- The first concrete case: **delta (and vega) of the equity vanilla under the MC Black engine**, whose
  analytic greek (R2.2) is the exact convergence target and whose `sensitivities.py` pathwise/LR estimator
  (JÄCKEL ch 11, already built) is an **independent second method** to cross-check against.

## The config question, ruled (the R1-deferred item)
There is **no dispatch knob**, because the MC config is a **model field**, not a parameter threaded through
`price()`. `black_mc` already carries a `MonteCarloConfig` (paths, seed); the engine reaches it through
`model`, exactly as it reaches market data through `model.market` (§3 — the model carries everything the
engine needs). So a **test** asks few paths and **production** asks many by constructing the model with the
config they want — they differ by the *model they pass*, never by a dispatch flag or an ambient setting.
This is the §6-honest answer: the "config-aware dispatch" the R1 note worried about does not need to exist.
The greek framework passes nothing extra; it bumps the snapshot/model and the config rides along on the
model, and the returned greek's SE is projected from the paired-path estimates (the §3 `MonteCarloEstimate`
→ `PricingResult` projection, here one level up, into a greek estimate).

State this in the docstring as the ruling, and give it a **test**: two models differing only in
`MonteCarloConfig.paths` produce greek estimates whose SE ratio tracks `√(N₁/N₂)` — the config reaching the
engine through the model, observable as the band it buys.

## Pieces, layer, reuse
- **Extend `finite_difference_greek`** (L5) to detect an estimate-valued price and propagate the SE through
  the central difference under CRN. **Do not** duplicate `sensitivities.py` — that module is the Black-
  specific *analytic-weight* estimator (pathwise/LR); this is the **generic** FD-of-any-MC-engine path, the
  method a desk uses when no closed-form pathwise weight exists. The two meet only at the cross-check below.
- **Reuse anchors to GREP before build** (the §10 reuse-anchor rule — Cowork verified at spec time):
  `src/pricebook/risk/finite_difference.py` (the R2.1 framework — the thing extended, confirmed present),
  `src/pricebook/foundation/mc_estimator.py` (`MonteCarloEstimate`, `estimate` — the SE primitive),
  `src/pricebook/models/black_mc.py` (`MonteCarloConfig`, the seedable MC Black engine),
  `src/pricebook/risk/sensitivities.py` (the pathwise/LR cross-check method — present, Black-only).
- **No new value object expected** (the greek estimate *is* `MonteCarloEstimate`); if CRN seed-pairing wants
  bundling beyond the 5-field limit, group concretely (§7) and raise it — do not raise the limit.

## Oracles (RED-first, §4) — RED-first restored this tranche (0488)
1. **The MC greek converges to the ANALYTIC greek** (R2.2 is the exact target): `|FD-of-MC delta −
   analytic delta| < k·SE`, the SE measured from the **paired CRN paths the greek consumed** (not a
   re-simulation — T17: a re-sim gives the SE of different paths, so the band would not describe this
   greek). State `k` and the resolution. **The SE is computed from the per-path DIFFERENCES, not by
   combining the two reported price SEs** (Code's 0489 watch): the SE of a difference is not the
   difference of the SEs, so compute it from `[f(+h,z) − f(−h,z)]/2h` per path `z` and **assert the
   per-path-difference SE disagrees with the naive combined-SE** — demonstrate the T17 distinction,
   do not assert it.
2. **The SE shrinks at the CLT √N rate** (the estimator's asymptotic normality — owned by `foundation.
   mc_estimator`, textbook CLT, not a new source; and
   confidence interval): quadruple the paths, the SE halves. Assert the **rate**, not one path count (the
   band-resolution discipline for a greek — a greek converging at the wrong rate is invisible to a single
   N, the T25 detector on the statistical axis). Measure the regime where it holds.
3. **CRN is PROVED to be doing work — and the pairing is asserted DIRECTLY, not inferred from the
   variance** (Code's 0489 watch, the stronger half): assert the `±h` reprices **consume bit-identical
   draws** — the two runs' draw sequences are equal — because a variance-ratio test alone would pass even
   while CRN silently degrades (an engine that seeds from something that *moves with the bump* still
   reduces variance somewhat, so the ratio test cannot see a partly-broken pairing). The direct
   draws-identical assertion is the requirement oracle; the variance effect is its companion: an FD-of-MC
   delta with **independent** seeds across `±h` has materially larger SE than the CRN-paired one (the T15
   "assert the wrong variant fails" shape — proves the control is load-bearing, not decoration). Both,
   because they catch different failures: broken pairing (the direct assertion) vs a pairing that exists
   but does nothing (the ratio).
4. **Cross-check against the independent second method**: the generic FD-of-MC delta and
   `sensitivities.py`'s **pathwise** delta agree within their combined SE on the Black vanilla (two methods,
   different code, the shared-source-error-catching oracle §4). Note — do not rebuild — the §11.5 Lipschitz
   boundary already in `sensitivities.py`: pathwise returns **exactly 0** on a digital where only LR holds;
   that reduction-with-companion is cited, the capability is not re-added here.
5. **The estimate is UNBIASED before it is credited** (§4's variance-reduction rule): the CRN-differenced
   greek's **mean** still hits the analytic greek as N → ∞ — CRN reduces variance, it must not move the
   mean. A control/recycling that biased the greek dies against the analytic target.
6. **Parity / sign on the estimate:** `Δ_call − Δ_put = e^{−qT}` holds on the *estimates* within their SE;
   a call's estimated delta ∈ (0, e^{−qT}) — swept non-degenerate.

## Degeneracy premises (§4 / §9 — the standing premises)
- **Enough paths that the band is non-vacuous** (state, from measurement, the smallest delta error the
  band rules out at the committed N — T17). Not so few the SE swamps every defect; not so many `slow` tips.
- **A payoff where the convergence is non-trivial** — near the money (delta ≈ e^{−qT} or 0 deep ITM/OTM is
  the degenerate zero the greek cannot be seen in).
- **The R1 registered-test-pricer premise does NOT apply to the convergence anchor** — a test pricer with a
  known exact value has no SE and cannot exercise the MC path; the anchor here is the *real* analytic Black
  (R2.2) against a *real* MC Black, both exercised. (The estimate-population R1 premise — the suite must
  carry ≥2 estimate pricers — is satisfied by construction here; note it.)
- **The CRN seed is shared across ±h or oracle 3 is the point of the tranche** — the premise that the
  variance control is load-bearing, asserted as its own test, not assumed.

## Provenance / gates
- Provenance headers; `fields` ≤5; `acyclic`/`layers` green (greek framework L5, consumes `price()` + the
  L1 bump; nothing above imported).
- **`references.md`: NO flip. `PAGES-2018` stays `in-hand`** (ruled 0492 — nothing is built against it;
  pre-authorising the flip was a spec error, and the `references` gate correctly rejects even a disclaiming
  mention of the key in a provenance header). JÄCKEL already worked-from; it is cited for ch 11.
- Version → **v0.93.0**; floor from the collected count; one `CHANGELOG` entry.
- **Status page:** the Greeks column advances — `pathwise_greek`/`mc_estimate_greek` (name Code's at build;
  the obligation is "a greek of an MC estimate, carrying its SE, converging to the analytic target") moves
  to **built**; the generated greeks row already counts `sensitivities.py` and will now count the generic
  MC-FD path too.
- `slow`: an MC greek reprices a book per `h` per path count; **measure CI, not local** (§9). If it tips,
  lossless-first (share one draw set across the strikes of a convergence sweep — the OI-5 pattern) then a
  ledgered `slow-test-exempt` with a named removal trigger; **do not trim the convergence-rate sweep** — it
  is the load-bearing oracle (§9's "the timing gate must not shrink an oracle's power").

## Out of scope (→ R2.4+)
- **Book-level / bucketed** greeks (R2.4 — delta per curve pillar, vega per vol point, on the R1
  `Position`/`MtMReport`; per-pillar rho is there, not here — a parallel shift is total rho).
- **Generalising pathwise/LR to an arbitrary payoff** (the tangent-process-per-product lift) — deferred
  unless a product pulls it; the generic FD-of-MC is the method that works on *any* engine today.
- **Second-order / cross** (vanna, volga, cross-gamma — R2.5).
- **AAD / adjoint** greeks (`SAVINE`, not held) — the speed pull, a later R-track tranche.
