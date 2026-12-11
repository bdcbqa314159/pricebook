# FX1 — the FX vanilla (Garman–Kohlhagen) + the representation's currency-generality test

**Cowork spec, 2026-12-11.** The first tranche of the FX arc (`docs/fx_arc.md`), the literature swing
after R3. It opens the one asset class the tree has never touched, and it carries the arc's **dual role**:
a book-grounded pricing pull (the GK vanilla, oracled against Clark's closed forms) **and** the first
real exercise of the §0 representation across two currencies. Source: **`CLARK-2011-FX`** (ch 2), which
flips `in-hand → worked-from` at this, its first citation (the `references` gate enforces it).

## Target — a product worth having
- An **FX European vanilla** (a call/put on a currency pair, struck in the pair's quote convention),
  priced by **Garman–Kohlhagen**: Black–Scholes with a **domestic** and a **foreign** rate, the rates
  entering as the two currency discount curves the snapshot already carries.
- The deliverable is the vanilla **and** the representation it forces: a `CurrencyPair`, an FX spot in the
  snapshot, and an `FXVanillaOption` the §0 `Trade`/`Position`/`PricingRequest` contract holds with no
  equity-shaped assumption. FX1 is the first proof R1 is currency-general, not equity-general.

## The pieces, the layers, and the one convention that must be exactly right
- **`CurrencyPair` (L0)** — pulled from the stock (`_stock/.../money.py:278`): `base`/`quote`, **identity is
  the two currencies only** (the spot-settlement lag is a convention looked up elsewhere, never a field —
  the stock's audit-3.6 reason, which holds here: a lag on the identity would fragment dict keys). Purify
  it, oracle it (the name/identity round-trip), do not import its stock neighbours.
- **The FX spot in the snapshot (L1)** — a store keyed by `CurrencyPair` (one unit of base costs `spot` of
  quote), joining the snapshot's **one fields-exempt aggregate** as another keying dimension beside
  `equities`/`equity_skews`/`fixing_series` (see **OI-7 note** below — this is not a new exemption, it is
  the exempt aggregate doing exactly what its ruling anticipated). The two **discount curves** are already
  there: `curves.discount(currency)` keys by `Currency` (`market/curve_set.py`).
- **`FXVanillaOption` (L2)** — frozen data: `pair`, `strike`, `expiry`, `kind`, `notional`. Prices nothing.
- **The GK model (L3)** — carries its `MarketSnapshot` (§3), a flat `volatility` for FX1 (the smile is FX3).
  Whether it is a new `GarmanKohlhagenModel` or a currency-general reuse of the Black-family model is
  **Code's call at build** (§6 rule-of-two — the equity Black model and this share the `black_price` shape;
  whether that is one model or two is decided at this second consumer, not pre-decided here).
- **The engine (L4)** — mirrors `engine/equity_vanilla.py` exactly: invariant-6 check first (PV 0 for a
  settled option, before any market lookup), then the lookups, then `black_price`. **The GK forward is
  covered-interest parity, not a scalar-rate exponential:** `F = S · DF_foreign(T) / DF_domestic(T)`,
  discounting with `DF_domestic(T)`, `undiscounted = black_price(F, K, σ²T, kind)` (reuse
  `models/black.py:black_price` unchanged — the currency-general test of the Black core).
  **The convention that must be exactly right, and which the symmetry oracle guards:** for a pair
  base/quote, the payoff is in the **quote** currency, so **domestic = quote**, **foreign = base**;
  `DF_domestic = curves.discount(quote)`, `DF_foreign = curves.discount(base)`. Getting this backwards
  inverts the forward — which is precisely what oracle 3 is built to catch.

## Oracles (RED-first, §4) — obligation, not form
1. **The GK closed form — pointwise, both renderings (Clark §2.8).** Transcribe the European GK price in
   `-raw` and `-layout` and reconcile (§4 independence); it is `DF_d(T)·[F·N(d₊) − K·N(d₋)]` for a call,
   which is `DF_d · black_price(F, K, σ²T)` — so the transcription anchor is the `d±`/forward construction,
   not `black_price` (already verified since T5).
2. **FX put–call parity — a requirement oracle, all strikes.** `C − P = DF_foreign·S − DF_domestic·K`
   (equivalently `DF_d·(F − K)`), derived from the finance so it survives a transcription error. Every
   load-bearing FX formula carries at least one requirement oracle; this is FX1's.
3. **The domestic/foreign measure symmetry — the arc's SIGNATURE requirement oracle (Clark §2.7.2/2.7.3).**
   A call on `base/quote` struck `K` equals a (strike- and spot-scaled) put on `quote/base` struck `1/K` —
   the same option valued in the two currencies' risk-neutral measures. **State the obligation: the two
   valuations must agree under the inversion Clark derives; the build transcribes the exact scaling and
   reports it** (obligation-not-form — do not pre-commit the scaling factor here, Clark's derivation
   supplies it). This has **no equity analogue**, survives a transcription error, and is the oracle that
   catches the domestic/foreign convention being swapped.
4. **Reduction to equity Black at `r_f → 0`, with a companion (§4).** A flat foreign curve (`DF_foreign ≡ 1`)
   makes `F = S/DF_domestic` and GK collapses to the equity Black forward — **exact reduction**. It is
   vacuous alone (a no-op satisfies it), so a **companion exercises `r_f ≠ 0`** (a non-flat foreign curve
   moving the forward off `S/DF_d`), which is the `r_d ≠ r_f` premise made load-bearing.
5. **The forward via covered-interest parity — pin it directly.** `F = S · DF_foreign / DF_domestic`
   against an independent computation (a requirement; a mutation dropping `DF_foreign` or swapping the two
   curves must die — see premises).
6. **The two-measure derivation as an independent check (§4 derivation-step rule).** Clark derives the FX
   PDE from both the domestic (§2.3.2) and the foreign (§2.7.3) risk-neutral measure; the two derivations of
   one object are an independent cross-check the single closed form does not give — assert they agree.
7. **Invariant 6** — a settled FX option is PV 0 (the standing R-track premise), the fixture straddling the
   valuation date and **in the money** (so the fall-through intrinsic differs from PV 0 — the T40/F-4.1
   straddle-and-ITM premise).

## Degeneracy premises (§4 / §9) — FX's τ=1-family member
- **`r_d ≠ r_f` (the two discount curves differ), load-bearing throughout.** At `r_d = r_f` the forward is
  spot, the two-rate structure collapses to equity, and a mutation **dropping `DF_foreign`** or **swapping
  the domestic/foreign curves** survives. Assert `r_d ≠ r_f` as the premise and let the companion (oracle 4)
  and the forward pin (oracle 5) exercise it. This is the FX specialisation of the tenth degenerate-fixture
  shape (the arc doc names it).
- **The forward differs from spot** (`F ≠ S`), which `r_d ≠ r_f` secures — else oracle 5 is vacuous.
- **Both an ITM and an OTM strike**, and a non-unit `notional`, so the payoff scaling and the `N(d)` terms
  are non-degenerate (the τ=1 / zero-factor family).

## Representation test (the structural half — what FX1 proves about R1)
A `Position` holds an `FXVanillaOption` beside, say, an equity option; a `PricingRequest` values the book
against a snapshot carrying **two currency discount curves and an FX spot**; the `MtMReport` marks it. The
obligation: **no part of the §0 contract assumes a single currency or an equity shape.** If a seam is
missing (the spot has nowhere to live, a cross-currency mark cannot be expressed), that is FX1's finding —
the point of the currency-general test is to surface it. The `Money` currency-mixing guard (L0) is the
backstop that a cross-currency sum is refused, never silently added.

## Reuse anchors (GREPPED at spec time — all present, 2026-12-11)
`models/black.py:black_price` (L3, reused unchanged); `market/curve_set.py` `discount(currency)` (curves
already keyed by `Currency`); `engine/equity_vanilla.py` (the invariant-6 → lookup → `black_price` pattern
to mirror); `foundation/money.py` `Currency` + the mixing guard (present) and **`CurrencyPair` in the stock**
(`_stock/.../money.py:278`, to pull); `market/snapshot.py` the fields-exempt aggregate (to extend with the
FX-spot store). `black_delta/gamma/vega` also exist (noted for **FX4**, not used here).

## Provenance / gates
- Provenance headers on every new `src/` module; `acyclic`/`layers`/`fields` green (the FX-spot store joins
  the **existing** fields-exempt aggregate — no new exemption). **`references.md`:** `CLARK-2011-FX` flips
  `in-hand → worked-from` at this first citation; the `references` gate enforces the flip. Add a
  `crosscheck:` target (QuantLib GK is a natural one) or `crosscheck: none — <reason>` per §8. Version →
  next in sequence; floor from the collected count; one `CHANGELOG` entry.

## After FX1
FX2 (the delta conventions — Clark ch 3.1–3.3), then FX3 (the market smile), FX4 (the first non-equity greek
set — the coverage-map filler), FX5 (the capstone). Per `docs/fx_arc.md`.

---

### OI-7 note (the `MarketSnapshot` fields-exempt marker — the design question Code left for Cowork)
FX1 **touches** OI-7 and **does not force it**. The snapshot's one fields-exempt aggregate exists because it
is a legitimately-wide bag of per-keying-dimension stores (curves by key, fixings by index, equities and
skews by ticker); the FX spot is **one more keying dimension** (by `CurrencyPair`), exactly the growth the
T60 ruling anticipated when it took the exemption and **deferred the bundle**. Adding `fx_spots` is more
evidence toward a future `quotes` bundle, **not** a trigger to build it now (§6 — the bundle is decided at a
real consumer that wants `market.quotes.*`, and nothing does yet). **Ruling: OI-7 stays open, the exemption
stays, the T60 defer holds; FX1 adds its keyed store under it.** Revisit the bundle when a consumer needs
the grouping, not because the bag grew by one.
