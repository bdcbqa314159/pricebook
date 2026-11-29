# Arc plan — R2: greeks (the second structural arc; the library starts to RISK a book)

**Opens 2026-11-29 at v0.89.0, after re-audit #10.** The second column of the 1.0 purpose: **sensitivities**.
R1 made the library value a book; R2 makes it *risk* one. Architecture-first, oracle = the **verified
catalogue** — the charter already names the shape: *an analytic greek as the exact target; FD → analytic at a
measured rate (T25); a greek satisfies the pricing PDE / parity (a requirement oracle).* No new source; the
sensitivities are derivatives of closed forms we already verified.

## Layer
Greeks are **L5 (RISK — on the engine + a `Priceable` protocol)**, per §2. The **bump primitive** (perturb a
frozen `MarketSnapshot` factor → a new frozen snapshot) is L1-level (the snapshot is L1, immutable, so a bump
is a new one — the R1.5 scenario-preview machinery formalised). The FD-greek engine consumes `price()` → L5.
Dependencies point DOWN into the engines; nothing above is imported.

## The oracle discipline for greeks (the catalogue is the oracle)
1. **Analytic greek = the exact target.** Where a closed form has a differentiable price (Black), transcribe
   the analytic greek (`delta = N(d₁)`, `vega = F·n(d₁)·√T`, …) and verify it pointwise (§4).
2. **FD → analytic at a MEASURED RATE** (the T25 rate-detector): a central difference converges at **O(h²)**
   — halve the bump, the error quarters. A greek that converges at the wrong *rate* is a defect a single
   bump size cannot see (the reduction-rate family). This is the generic anchor for any engine without a
   closed-form greek.
3. **Requirement oracles the finance forces:** put-call parity on delta (`Δ_call − Δ_put = e^{−qT}`); the
   pricing PDE (`θ + ½σ²S²Γ + (r−q)SΔ − rV = 0`); a greek's sign (a call's delta ∈ (0,1)).
4. **The standing R1 premises carry:** registered test-pricers with known values; the estimate-population
   requirement; the test-pricer-only-axis ceiling; the refusal-oracle clause (now §4).

## The tranche spine (order; ruled per-tranche at build)
- **R2.1 — the FD greek FRAMEWORK** + the first analytic-anchored greek (**delta** of an equity vanilla under
  Black). The bump primitive, `finite_difference_greek`, the analytic `N(d₁)` target, the O(h²) convergence,
  put-call parity. The generic engine that risks *any* priceable. `docs/tranches/88_fd_greek_framework.md`.
- **R2.2 — the analytic greek set** (Black delta/gamma/vega/theta/rho) — the exact targets, faster than FD,
  and the oracle anchors R2.1's FD converges to; the PDE as a cross-greek requirement.
- **R2.3 — greeks of an MC ESTIMATE** (pathwise / likelihood-ratio — `PAGES-2018` is the held reference;
  the structural track's first use of a shelved source). **This is where the R1-deferred config-aware-dispatch
  / real-MC-band question is RULED** (a test asking 200 paths where production asks 50,000; the §3-contract
  shape decision) — it has to be, because a pathwise greek needs a real SE flowing through.
- **R2.4 — position/book-level greeks** — aggregate trade greeks into a book's risk, **bucketed** (delta per
  curve pillar, vega per vol point) — the desk's actual risk report, on the R1 `Position`/`MtMReport`.
- **R2.5 — second-order + the capstone** (gamma, cross-gamma) + a mixed book's full greek report (the "risk
  a book" demo, the R1.5 shape one column over).

## Deferred / out of scope (→ `to_go_deeper`, R-track)
- **AAD / adjoint greeks** (`SAVINE` is the reference, not held) — fast greeks for a large book; a later pull
  once FD/analytic/MC greeks exist and speed is the pull.
- Scenario/stress proper (R3), lifecycle (R4), VaR/time-series (R5 — the statistical-oracle tier).

## After R2
FX is the literature arc after R2 (the test the representation + greeks are currency-general). The swing
resumes at re-audit #11's track switch.
