# FX — the foreign-exchange arc (the literature swing after R3)

**Cowork arc plan, 2026-12-06.** The literature arc the track swings to at the R3 close (§1 swing-default;
re-audit #12's coverage map concurs). Source: **`CLARK-2011-FX`** (Clark, *Foreign Exchange Option
Pricing: A Practitioner's Guide*, 2011) as primary, **`WYSTUP-2006-FX`** (Wystup, *FX Options and
Structured Products*, 2006) as the cross-source second. Both `in-hand` (registered 0543); each flips to
`worked-from` at the first tranche that cites it.

## Why FX, and why now — the arc has a DUAL role

FX is the one asset class the tree has never touched, and it is the **currency-general test of everything
R1–R3 built** — so this literature arc carries a structural payload the book-grounded arcs before it did
not:

1. **It tests R1's representation for currency-generality.** Every product so far lives in a single
   currency; an FX option's payoff currency and its two rate curves (domestic and foreign) are the first
   real exercise of the §0 representation contract across currencies. The foundation is already half-built
   for it — `foundation/money.py`'s `Currency` *keys a curve by value* ("which is what a snapshot needs",
   its own docstring), and **`CurrencyPair` sits in the stock awaiting its first puller** (`_stock/.../money.py`,
   with the indexation-lag question already considered). FX is that puller. If the representation needs a
   seam it does not have, FX is where it shows — which is the point of the test.
2. **It pulls the first NON-EQUITY analytic greek set.** Re-audit #12's coverage map is blunt: greeks are
   **equity-only** (`STATUS.md`), so the 1.0 line "risk a position *for the asset classes a desk trades*"
   is unmet on the greek axis. FX's greeks have structure equity's cannot test — **two rhos** (domestic and
   foreign) and a **convention-dependent delta** — so building them proves R2's greek *framework* (bumps,
   FD companion, analytic-vs-FD) is asset-class-general rather than equity-shaped. This is the thinnest side
   of the tree, and FX is where it thickens.

So the arc is graded the literature way (oracle = Clark's closed forms + requirement identities) **and**
re-proves the structural catalogue currency-general at each step.

## The oracle discipline for FX (the arc-level §4)

- **The domestic/foreign measure symmetry is FX's SIGNATURE requirement oracle.** A call on CCY1CCY2 is a
  (strike-scaled) put on CCY2CCY1 — the same option seen from the two currencies' measures (Clark §2.7.2/
  2.7.3 derives both). It is a property the finance must satisfy, so it **survives a transcription error**
  that a source-value oracle would share with the code (§4 requirement-oracle rule), and nothing in the
  equity/commodity tree has an analogue. Every load-bearing FX formula carries it.
- **Clark DERIVES, so earlier steps are independent checks** — the recurring value already banked twice on
  `CLARK-2014` (§4 derivation-step rule). The FX PDE is derived from **both** the domestic and the foreign
  risk-neutral measure (§2.3.2, §2.7); the two derivations of one object are an independent cross-check
  available without a second rendering. And `WYSTUP-2006-FX` ch 1 renders the same delta/smile machinery —
  a cross-source pair, **once confirmed they render the same object** (the T17 different-order-approximation
  hazard: check before treating one as the other's check).
- **The FX-specific degenerate fixture: `r_d = r_f` collapses the two-rate structure to equity.** When the
  domestic and foreign rates are equal the forward is spot, one rho is the negative of the other, and the
  dual-rate terms vanish into an equity-shaped single-rate option — so a mutation dropping `r_f`, or swapping
  the two rates, **survives** a fixture built at `r_d = r_f`. This is the arc's τ=1-family member (the tenth
  degenerate-fixture shape, specialised to FX): assert `r_d ≠ r_f` as a premise wherever the two-rate
  structure is load-bearing, and build a companion that separates them. **A second convention degeneracy:**
  premium-adjusted and unadjusted deltas coincide where the premium is zero, and ATMF = DNS where the smile
  is flat — a fixture must separate each (the T13 `τ=1`-separates-two-readings shape, in delta conventions).
- **The smile recovery is an INVERSION — its round-trip is non-telescoping only if built and repriced by
  independent code.** The market quotes ATM + risk-reversal + butterfly (market strangle), not strikes;
  recovering the smile is solving for the smile strangle that reprices the market strangle (Clark §3.7.1).
  The reprice round-trip is the natural oracle, but it telescopes if construction and repricing share the
  convention — so the correctness anchor is a non-telescoping check (the recovered 25Δ vols reprice the
  market strangle to its *quoted* vol through an independent vanilla path), plus the reduction below.
- **Reductions carry companions (§4).** GK → equity Black at `r_f = 0` (exact, needs an `r_f ≠ 0` companion);
  the smile → a flat vol at zero RR and zero BF (exact, needs a skewing-RR / convexifying-BF companion). An
  `α→0`-type limit in any FX smile parameter earns a convergence **rate in a measured regime**, not a band
  (T66/T67), and the sound regime is measured per model, never inherited.

## The tranche spine (order; ruled per-tranche at build)

Product-pull throughout — each tranche is a product worth having that drags in exactly the core it needs.

- **FX1 — the FX vanilla: spot, forward, and the Garman–Kohlhagen European (Clark ch 2). DONE (T109,
  v0.111.0).** `CurrencyPair` pulled, `fx_forward` at **L1** (market data from market data, `dividend_forward`'s
  precedent — corrected my spec's engine placement), GK reuses `black_price` on the CIP forward, notional in
  base / premium in quote. The domestic/foreign measure symmetry oracle read 0.0 (legs 23,250× apart). The
  currency-general reprice, and the arc's representation test. Pull `CurrencyPair` from the stock (L0); a
  snapshot carrying a **domestic and a foreign** discount curve keyed by currency (the `Currency`-keys-a-curve
  design, exercised for the first time); an `FXVanillaOption` product (pair, strike, expiry, call/put). The
  engine is **Garman–Kohlhagen = Black with `r_f` as the foreign "dividend yield"** — a reuse of the equity
  Black path (`engine/equity_vanilla.py` computes `dividend_forward` then a Black valuation; the GK forward
  is `S·e^{(r_d−r_f)T}`, the same cost-of-carry shape as the equity and commodity forwards — a **rule-of-two
  extraction candidate** for a shared forward, ruled by Code at build, not pre-decided here). Oracles: the GK
  closed form (Clark §2.8); **FX put-call parity** `C − P = e^{−r_f T}S − e^{−r_d T}K` (requirement, all
  strikes); the **domestic/foreign symmetry** (the signature oracle); the `r_f → 0` reduction to equity Black
  with an `r_f ≠ 0` companion; and the two-measure derivation as an independent check. Premise: `r_d ≠ r_f`.
- **FX2 — deltas and the delta↔strike map (Clark ch 3.1–3.3, 3.5). DONE (T111, v0.113.0).** The five delta
  conventions (pips/pct × spot/fwd, simple), the DNS strikes pinned by their defining identity *and* Clark's
  worked numbers in both branches, and a delta→strike map that **names its branch** — the premium-adjusted
  call delta peaks (0.726 at K/F 0.788) rather than inverting, so the market's falling branch is bracketed
  with `premium_adjusted_peak_strike` as named surface and a refusal above it. L3. (The spec's "the
  conversions invert" was a form-error for 2 of 5, caught at build — the §4 obligation-not-form lesson,
  carried into FX3's recovery.) The product-pull: a vol surface is quoted
  in delta, so nothing downstream can consume it without converting a delta to a strike. The "law of many
  deltas" (pips/percentage, spot/forward, premium-adjusted, simple), the FX delta conventions, and the ATM
  conventions (ATMF, delta-neutral straddle). Oracles: each delta closed-form (§3.2); the **pips↔percentage
  equivalence** and the premium-adjustment identity (requirement identities, all strikes); the
  delta→strike→delta **round-trip** built from independent directions (non-telescoping self-consistency); the
  DNS/ATMF strikes closed-form. The first genuinely FX-specific content, no equity analogue — convention
  fixtures must separate adjusted from unadjusted (the degeneracy premise above).
- **FX3 — the market smile: market strangle, smile strangle, risk reversal (Clark ch 3.6–3.7, 3.9–3.10).
  DONE (T112, v0.114.0).** The recovery from ATM/RR/market-strangle quotes, Clark's worked example reproduced
  end to end, and the market/smile-strangle distinction pinned. The (3.22) misprint ruled by condition
  (3.17) — the project's second source-misprint correction, logged in the register. Obligation-not-form paid
  off: the recovery is uniquely solvable (monotone mismatch), floor set from the measured turn, not the full
  positivity range. L3, `black_price` direct. The
  Recover the smile from the ATM/RR/BF quotes the market actually gives, so any struck FX option can be
  priced. The smile-strangle-from-market-strangle algorithm (§3.7.1 — the inversion) and a smile interpolation
  (polynomial-in-delta §3.9, and/or **SABR** §3.10 — reuse `models/smile.py` / the T71 smile models, a grepped
  reuse anchor). Oracles: the market-strangle reprice round-trip through an independent vanilla path
  (non-telescoping); the RR/BF decomposition (RR skews, BF convexifies — each its own companion); the
  zero-RR/zero-BF → flat-smile → GK reduction with a skewing/convexifying companion. This is where FX's smile
  departs from the equity/commodity smile: delta-space and convention-dependent.
- **FX4 — the first non-equity analytic greek set. DONE (T114, v0.116.0).** Delta/gamma/vega/theta and the
  **dual rho** (domestic +0.643 / foreign −0.747 — opposite sign, distinct magnitude), with R2.1's
  `finite_difference_greek` reused **unmodified** as the FD companion (the proof R2's framework is
  currency-general) and the coverage map now showing an fx greek row. Greek closed forms from **Wystup
  §1.2.3** (the spec mis-cited Clark ch 2, which has no greeks — logged in the register). `currency_curve_bump`
  a §6 sibling of `curve_bump`. vanna/volga deferred to FX5. Risk an FX
  option: FX delta/gamma/vega and the **two rhos** (domestic and foreign), plus vanna/volga for the smile.
  The coverage-map tranche — it fills the `STATUS.md` non-equity greek gap. Oracles: the **R2.1 generic FD
  greek** (`risk/finite_difference.py` — reused unchanged, which is the currency-general test of R2's
  framework) as the companion to each analytic closed form; the **dual-rho requirement** (a shift in the
  domestic curve and in the foreign curve move the price through distinct channels — a structure the equity
  single-rho cannot test; the `r_d ≠ r_f` premise is load-bearing here); the convention-consistency of the
  analytic FX delta with FX2's delta map. Mirrors `risk/analytic_greeks.py:equity_option_delta`'s shape.
- **FX5 — the capstone. DONE (T115, v0.117.0 — the FX arc CLOSES).** A mixed FX book (EURUSD + GBPUSD,
  shared quote currency) priced (GK + smile), risked and stressed, composing R1–R3 with **no new pricing
  code** — the stronger claim, since `attribution.py` computes the spot×vol cross term by finite-differencing
  `book_greek`, so vanna/volga stay deferred (nothing consumes them, §6). Residual rate 6–11 across three
  halvings, T100 regime honoured. The sweep hardened the greek-layer invariant-6 guard FX5's settled oracle
  hadn't reached. Finding ruled (0580): a *cross-payout* book (pairs with different quote currencies) →
  `to_go_deeper` (oracle-able cross-currency MtM), **not** out_of_method. Ties R1–R3 together, currency-general.
  **The original line:** the capstone: an FX book under the smile, risk + scenario (ties R1–R3 together, currency-general).
  A mixed FX book (a GK vanilla + a struck option priced off the FX3 smile), its greeks (FX4), and a
  scenario/P&L (R3's machinery, now currency-general — a spot shock, a vol-surface shock, and a **two-rate**
  curve shock, which a single-rate book never exercised). The "risk an FX position" demonstration and the
  proof that R1 (representation), R2 (greeks) and R3 (scenario/P&L) are all currency-general. Oracles are the
  composition identities + the R3.2 residual rate on the FX book (the catalogue anchor), plus the arc's own
  requirement oracles at book level.

## Deferred / out of scope (→ `to_go_deeper`, pulled by interest)

The arc builds the **vanilla + smile + greeks + risk** spine; Clark's later chapters are parked, each a
genuine come-back-same-method pull:

- **Fourier/characteristic-function pricing and leptokurtosis** (Clark §2.15–2.16) — reuses the held
  Fourier machinery (Bates/Heston); pulled if an FX model needs the CF route.
- **Full volatility-surface construction** (Clark ch 4 — flat-forward temporal interpolation, holidays/
  weekends/intraday) — the production surface machinery; the arc builds the single-tenor smile, not the
  term-structure construction, unless a book needs cross-tenor interpolation.
- **Local volatility / Dupire in FX** (Clark ch 5) — reuses the held Dupire work; pulled by a local-vol FX
  book.
- **Stochastic volatility in FX** (Clark ch 6) — reuses the held Heston/SABR; pulled by a stoch-vol FX book.
- **First-/second-generation exotics** (Clark ch 8–9 — binaries, barriers, then the exotic zoo) — the
  exotic pull, by interest.
- **Multicurrency options** (Clark ch 10) — quantos, baskets across pairs; overlaps the cross-currency-basis
  item already in the `LICHTERS` `to_go_deeper`, and the natural meeting point of the FX and CSA arcs.
- **Longdated FX** (Clark ch 11) — stochastic rates × FX; reuses the held short-rate arc (G2++/HJM).

## After FX

Re-audit #13 at the arc close is the next track switch — the swing is due to the **structural** track, and
**R4 (lifecycle / XVA-on-position)** is the queued structural arc, with **R5 (time-series / VaR — the
statistical-oracle tier)** the last structural column. Whether FX's representation pull (`CurrencyPair`, the
dual-curve snapshot) or its `r_d ≠ r_f` degeneracy premise graduate to a §4/§9 clause is a re-audit-#13
charter-pass question, ruled then, not here.
