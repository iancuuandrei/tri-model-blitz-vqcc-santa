## Method

The engine is a standalone Rust crate in `rs/` (`opus55.exe`). It works on value-level programs (each instruction is `r = a op b` over values). Registers are assigned only at the end by a liveness allocator, so any program whose live set fits in 48 registers is accepted.

### 1. Exact shortest-extension search from a live pool (`rs/src/search.rs`)

For the current live pool R (at most 44 values):

- **F1** is every `a op b` over R (about 2|R|² values). It is hashed, sorted by value, and rebuilt on every pool change.
- **F2** is `(F1 value) op (pool value or itself)`, about 1M values. It is built lazily, only when a level-4 or level-5 query needs it. Levels 2 and 3 are answered without F2: "t ∈ F2" holds iff some pool-predecessor of t is in F1, which costs 6|R| F1 lookups.
- **Joins by structural level:**
  - L0: pool. L1: F1. L2: F2.
  - L3: pool-predecessor ∩ F2, and F1⋈F1.
  - L4: two-step predecessor ∩ F2, F2⋈F1, and predecessor ∩ F1⋈F1.
  - L5: F2⋈F2 and predecessor ∩ F2⋈F1, with an optional three-step predecessor ∩ F2.
- **Plan choice:** among equal-length plans, plans with small (reusable) intermediates are preferred, and F2 keeps the recipe whose F1 operand is smallest. This is how the register-aware rounding of Theorem 1C works in practice: the search finds `T = (H ± d0)·q ± d1` with every constant taken from the live pool.

### 2. Backward divisibility beam for far targets (Theorem 2, mechanism A)

When a target is beyond L5, a beam (width 96) searches residual chains:

- `R → (R ∓ f)/e`, where e and f are any live register (the full live pool, with no separate setup bank);
- multipliers e built in F1 (e ≥ 2¹⁰, at a cost of 3 per step), and offsets taken from the F1 minimum residue;
- gap steps `R → R − B` or `B − R` against big live values B, such as earlier targets.

A branch terminates when the residual is at L≤2. Before this beam existed, random targets were 30–40% more expensive than the donors.

### 3. Greedy constructive compiler with structure hints (`rs/src/driver.rs`)

Targets are built cheapest-first. Ties are broken by a lookahead score: how many other goals the plan's new values bring within 1–2 ops. Eviction is class-based LRU in this order: (1) ordinary large values, (2) small constants below 2²², (3) hint values. Values created in the current step are never evicted.

Hints are forced pseudo-targets, built first:

- Theorem 1A/1B bilinear basis U and hubs Uₐ·U_b (from `py/hints.py`, which reuses Theorem Lab B's recovery);
- multiplier-primitive constants, the shared divisors of the hub multipliers q (`py/consts.py`);
- general ACD hidden hubs from continued-fraction clustering of target ratios, which also cover the "multiplicative" family whose hubs are not Uₐ·U_b (`py/acd.py`).

Variant sets: `quick` uses 4 hint modes, `q8` uses 8 (none / U+hubs / U / U+hubs≥2 / consts+U+hubs≥2 / consts+U / ACD / U+hubs≥2+ACD).

### 4. Ruin-and-recreate LNS (`rs/src/lns.rs`)

Destroy operators:

- any single value, re-derived before its first remaining user using only values defined earlier;
- 2–4 neighbouring leaf targets;
- 2–4 random leaf targets;
- a hub group: the leaf targets most related (by `q·v + r` relevance) to a random big value;
- a large random ruin of 5–8 targets.

Repair is the exact search (L≤5), then the beam, on a relevance-selected pool of at most 52 values: small constants first, then the big values most related to the goals.

Acceptance:

- a move is accepted if it is strictly shorter or of equal length (plateau move);
- after 400 stalled moves, moves that are 1 op longer are allowed with 4% probability, and the walk resets to the best program if it drifts 3 ops above it.

Every accepted move is register-allocated and coverage-checked.

### 5. Pipeline and merge

`--mode pipe` runs, per puzzle, every constructive variant and then LNS on the two best distinct constructions. `py/assemble.py` takes the per-puzzle minimum over the donor-min CSV and all of my outputs. It re-checks every program with an independent Python interpreter of the referee rules and runs the unmodified official `elf-calc.exe verify`.

### Negative results (kept for the record)

- **Donor-cone replay** (multi-IR grafting of each target's ancestor cone from donor programs) is worse than constructing from scratch. Donor cones depend on the donor's own target order and on its shared gap chains.
- **Graft**: keeping the donor's random half and rebuilding only the hint-covered targets fails twice over. Register pressure rises, and the donor's *exclusive* cost for those targets is already low (about 41 ops for 15 targets on scored_0857), because the donor intertwines them with the random half.
- **LNS applied directly to donor programs** finds almost nothing (1 op in 160 s on 8 test puzzles). Those programs are already local optima of other agents' LNS. Gains come from a different global structure (constructive with hints) followed by LNS.
- **Tiny puzzles:** an exact BFS over value-sets proves all 16 donor programs optimal.
