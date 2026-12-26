# R4.4 — XVA-on-position (netting-set CVA/FVA; the input-vs-remembered line, third consumer)

**Cowork spec, 2026-12-25.** The fourth R4 tranche (`docs/arcs/R4_lifecycle_xva.md`), and the arc's second
theme: lift XVA from the **single trade** (the T25–T29 XVA arc) to the **netting set / position**. A desk's
credit and funding risk is carried on a *netting set* — the agreement that counterparty exposures offset —
not trade by trade, and the number that matters is the CVA/FVA on the **netted** exposure. Structural arc —
oracle = the verified catalogue (the single-trade CVA).

## Why this is the XVA half of R4, and the L6 line it instances
R4.1–R4.3 were the lifecycle shell; R4.4 is **XVA-on-position** — a risk computation (L5) over an R1
`Position`, reusing the single-trade CVA/FVA on the position's netted exposure. It is the **third consumer
of the input-vs-remembered line** (R4.1 the market, R4.3 the exercise decision): the **netting set — which
trades offset against which — is an INPUT** (a legal agreement a desk has, not a number anyone derives),
and the **CVA/FVA is COMPUTED** over it. The library does not invent the netting set; it is given, like the
market.

## The one thing netting IS, and the mutation that misses it
The netted exposure is the EPE of the **sum** of the trades' values, not the sum of their EPEs:
`EPE_netted(t) = E[(Σᵢ Vᵢ(t))⁺]`, and because `(Σ x)⁺ ≤ Σ xᵢ⁺`, the **netting benefit** is
`EPE_netted ≤ Σ EPE_standalone`, so **netting-set CVA ≤ Σ standalone CVAs**. The whole tranche turns on
`EPE(Σ Vᵢ)` vs `Σ EPE(Vᵢ)`; a mutation that sums per-trade EPEs (ignoring netting) is the one to kill, and
it only dies where the trades **offset** (see premises).

## Oracles (RED-first, §4)
1. **Exact REDUCTION to the single-trade CVA at a one-trade set — the anchor by construction.** A netting
   set of one trade gives `CVA_netted = CVA_single` (T25–T29), exact. Vacuous alone (a no-op aggregation
   satisfies it), so it **requires the companion** below.
2. **The netting-benefit REQUIREMENT — the companion and the real teeth.** For a ≥2-trade set,
   `EPE_netted(t) ≤ Σ EPE_standalone(t)` at every `t`, with **strict** inequality where the trades offset,
   hence `CVA_netted ≤ Σ CVA_standalone` — derived from the finance (`(Σx)⁺ ≤ Σx⁺`), so it survives a
   transcription error. The mutation computing `Σ EPE(Vᵢ)` instead of `EPE(Σ Vᵢ)` dies here **on an
   offsetting set**. Pin the **magnitude** of the benefit against an independent computation of the netted
   EPE, not merely its direction (the T43 lesson — a benefit present but mis-scaled must die).
3. **The reduction is blind to netting; the companion is what exercises it (§4 reduction+companion).** The
   one-trade reduction cannot see whether netting was applied at all (a single trade nets with nothing), so
   it is structurally blind to the tranche's whole subject — the §4 "a reduction degenerates the very thing
   it should test" rule. The offsetting-set companion is mandatory, not optional.
4. **FVA-on-position follows the netted CVA** (`funding_valuation_adjustment` reuses the netted clean mark
   and CVA, T-?); assert it composes from the netted quantities, not per-trade.
5. **The netting set is an INPUT, not derived (the L6 line at L5).** A mutation that lets the aggregation
   *choose* which trades net (re-deriving the set) must die — the set is supplied, the CVA computed over it.

## Degeneracy premises (§4 / §9)
- **The trades OFFSET** — a ≥2-trade set with opposing exposures (a receiver and a payer, say), so
  `EPE_netted < Σ EPE_standalone` strictly and the netting benefit is non-zero. A **same-sign-only** set has
  `EPE_netted ≈ Σ EPE_standalone` and netting is invisible — the R4.4 member of the τ=1 / "a factor is
  invisible" family: a mutation ignoring netting survives a same-sign fixture. The offsetting set is the
  founding fixture.
- **Ordering** — the trade under test is **not first** in the set (the position-in-a-collection degeneracy
  axis, named 0601, carried into R4.4 by default rather than discovered in the sweep a third time).
- **A non-degenerate exposure** — the EPE non-trivial over the grid (not a flat or near-zero profile), so
  the benefit is measurable above the exposure's own noise (the MC path's SE, if the netted exposure is
  simulated — band it per R2.3/§4, the rate's home is an analytic profile where one exists).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-25 — all present)
- **Layer L5** (risk/), the XVA aggregation over an R1 `Position`; the netting-set membership is an input
  (on the `Position` or supplied — Code's §2/§6 call; it is *given*, per oracle 5). Reuse
  `risk/credit_valuation_adjustment.py` (`ExposureProfile`, `unilateral_cva_one_period` / the CVA
  functional — takes an **EPE profile**, deliberately, so R4.4 hands it the *netted* profile),
  `expected_positive_exposure` (the analytic EPE for the rate's home), `risk/mc_exposure.py`
  (`SimulatedExposure`/`mc_exposure_cva` — the netted exposure path, summed across trades),
  `risk/funding_valuation_adjustment.py`, R1 `Position`. `fields` ≤5.
- `crosscheck:` the single-trade CVA already carries QuantLib's; a netting-set target is natural — or
  `crosscheck: none — <reason>` per §8.

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** — the netted EPE is
  `EPE(Σ V)` by the same CREPEY-2026 definition the single-trade CVA cites; netting is the aggregation, not
  a new source formula. (If a netting-set CVA formula is transcribed from a source, that entry gains the
  citation — but the `(Σx)⁺ ≤ Σx⁺` benefit is a requirement, not a transcription.) Version → next; floor
  from the collected count; one `CHANGELOG` entry. **Status page:** book-level risk grows a netting-set
  CVA/FVA row.

## After R4.4
R4.5 — the capstone: a live book advanced through settlement, a fixing and an exercise (R4.1–R4.3), with
**XVA-on-position marked at each step** (R4.4), tying R1–R4 — "remember, value and risk a position over its
life." Then re-audit #14 and the swing: R5 (time-series / VaR — the statistical-oracle tier) the last
column. Per `docs/arcs/R4_lifecycle_xva.md`.
