"""L6 — the imperative shell: stateful, remembers, never computes.

The top of the spine (§2) and the layer §0 has promised from the start: *"functional core, imperative
shell — pricing is a pure function `price(product, model) -> result`; everything stateful is a thin
shell around it."* R1-R3 made a position markable, riskable and stressable; nothing until now let it
**remember** anything, which is the one dimension of "risk a position" the 1.0 line still lacked: over
its life.

**The discipline, and it is what keeps the rest of the tree honest.** L6 holds state and calls the L4
engine for every number; it prices nothing itself. Nothing below L6 imports it — `verify.py acyclic`
enforces that, and `shell: 6` sits at the top of its `LAYER` map — so §3's statelessness validation
(the suite staying green under parallel execution) is unaffected by a layer that is, by design,
stateful. A shell that computed a mark would put mutable state underneath the pure core, which is the
one thing the architecture is arranged to prevent.
"""
