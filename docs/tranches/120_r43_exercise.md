# R4.3 — exercise / early termination (the shell observes the engine's decision, and the book transitions)

**Cowork spec, 2026-12-25.** The third R4 tranche (`docs/arcs/R4_lifecycle_xva.md`). R4.1 settled known
flows, R4.2 remembered observed resets; R4.3 is the lifecycle event that **changes what the book holds** —
an option exercised **early** transitions to the state it exercises into. The new thing is *early*
termination (an interior exercise date): exercise *at expiry* is just the payoff settling, which R4.1
already does. Structural arc — oracle = the verified catalogue (the Hull-White Bermudan).

## Why early exercise is the event, and the line it must not cross
A Bermudan swaption exercising at an interior date `T_k` **enters the coterminal swap** (`BermudanTerms`):
the option leaves the book and the underlying `InterestRateSwap` takes its place. The shell's job is to
**observe** that transition and carry the new holding — **not to decide it.** The exercise decision
(exercise iff the exercise value `E(T_k) = (PS(T_k))⁺` ≥ the continuation value `C(T_k)`) is a property of
the engine's backward induction under the market at `T_k`; **re-deciding it in the shell would be
computing**, which §2 forbids at L6, and deciding it under a *later* market would be wrong (market-as-a-
parameter, the R4.1 ruling). So the shell asks the engine, at `T_k` under the market at `T_k`, "did this
exercise, and into what, at what value?" and transitions accordingly.

## The obligation (NOT the mechanism — §4, obligation-not-form)
- **The exercise decision and value are the ENGINE's, surfaced for the shell to read.** If the
  decision/value at `T_k` is buried in the induction, **extract it into named surface** so a test — and the
  shell — can reach it (the §4/T18 reachability rule: oracle the *steps*, here the exercise decision, not
  only the price). Whether that surface already exists or R4.3 adds it is Code's call; the obligation is
  that the shell **reads** the decision, never recomputes a policy.
- **The post-exercise book is the book with the option replaced by what it entered** (the coterminal
  `InterestRateSwap` for a physically-settled swaption; cash for a cash-settled option — pick the catalogue
  path that exists). `total_mark` of the post-exercise book, at `T_k` under the market at `T_k`, **equals**
  the exercise value `E(T_k)`.

## Oracles (RED-first, §4) — identities against the catalogue
1. **The post-exercise book identity — the correctness anchor.** Exercising at `T_k` and marking the
   transitioned book (swaption → the entered swap) equals the exercise value `E(T_k)` from the engine, at
   `T_k` under the market at `T_k`. A composition identity: the exercised-swaption book and the
   swap-it-entered book mark to the same number. A mutation entering the **wrong** swap (wrong span/strike)
   or at the wrong value breaks it.
2. **Value continuity across the exercise instant — the shell's conservation analogue.** When the option
   exercises (`E ≥ C`), its value just at `T_k` is `max(E, C) = E`, which is exactly the entered swap's
   value — so the book's total is **continuous** across the transition, no silent jump (the R4.1-conservation
   sibling, for a state change rather than a cash settle). A mutation exercising **sub-optimally** (entering
   when `E < C`, or failing to enter when `E ≥ C`) breaks continuity — and this is the oracle that proves
   the shell **read the engine's decision** rather than a weaker rule of its own.
3. **The decision is observed under the market at `T_k`, not re-decided later (§3 at L6, market-as-a-
   parameter).** Re-marking the exercised book at a later date does not re-open the exercise (it is a fact,
   like a settled flow or an observed fixing); and a mutation that lets the shell decide exercise under a
   *later* advance's market must die. Idempotent: a book already exercised stays exercised.

## Degeneracy premises (§4 / §9)
- **The option EXERCISES EARLY** — at an interior `T_k` (not the last date), ITM enough that the policy
  exercises (`E(T_k) ≥ C(T_k)` strictly for the fixture) — else nothing transitions and the oracle is
  vacuous. And a **companion where it does NOT exercise early** (`E < C` at the interior date, exercising
  later or at expiry), so oracle 2 distinguishes exercise from no-exercise rather than asserting a constant.
  The exercise must be **interior**, not at expiry (expiry is R4.1 settlement — the new path is early
  termination).
- **The R4 opening-state premise (0596):** the book holds non-zero opening realized cash *and* observed
  fixings before the exercise, so the transition must **preserve** them (an `advance` that rebuilt the book
  around the exercise and dropped prior state is the R4.1-defect shape, one event over).
- **A non-degenerate book** — the exercising swaption beside at least one other trade, so the transition
  touches one holding and leaves the rest (additivity, the T92 family).

## Pieces, layer, reuse (anchors GREPPED, 2026-12-25 — all present)
- Reuse `engine/hw_bermudan.py` (`BermudanTerms`, the induction's exercise value/decision — surface it if
  buried), `products/interest_rate_swap.py` (`InterestRateSwap`, the entered state), `products/swaption.py`,
  R4.1's `shell/lifecycle.py` (`LifecycleBook`/`advance`/`total_mark`), market-as-a-parameter. Layer **L6**
  for the shell transition; **if the exercise-decision surface is extracted, that is an L4 change** (a named
  step on the Bermudan engine) — `acyclic`/`layers` still down-only, L6 reads L4, never the reverse.
- `fields` ≤5 — the exercised state the shell remembers (which option, when, into what) is a small frozen
  record beside `realized` and `observed`; group if it pushes the limit (§6/§7 vocabulary). `advance`
  returns new state, never mutates.
- `crosscheck: none — a stateful shell over the pure core` (the exercise value is the engine's,
  cross-checked at T68).

## Provenance / gates
- Provenance headers; `acyclic`/`layers`/`fields` green. **No `references.md` change** (the Bermudan/
  exercise formula is `worked-from` since T68). Version → next; floor from the collected count; one
  `CHANGELOG` entry. **Status page:** the L6 row grows (settlement · remembered fixing · exercise).

## After R4.3
R4.4 (XVA-on-position — netting-set CVA/FVA, the single-trade reduction + the netting-benefit requirement),
R4.5 (the capstone — a live book over its life, advanced through settlement, a fixing and an exercise with
XVA marked at each step). Per `docs/arcs/R4_lifecycle_xva.md`.
