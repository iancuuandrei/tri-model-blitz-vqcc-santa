# Reproducing the #79 CPU lab

Use native 64-bit Windows. The local run used the existing Python 3.13 environment from the competition tools, NumPy 2.5.5, SciPy 1.18.1 and Strawberry MinGW g++ 13.2.0. No GPU library is imported. The build and workers direct temporary files here, disable Python bytecode, clear CUDA visibility and use one numerical thread per process. [common.py](common.py) enforces a 328 MiB Windows working-set ceiling before importing NumPy. Peak working sets are in the run receipts. Working set and committed virtual memory are different. The unmodified verifier needs large arrays, so the FCIDUMP cache is memory mapped.

In PowerShell from this directory run

    ./run.ps1 -Mode audit
    ./run.ps1 -Mode all

The first command checks the results and saved gate traces. The second runs the full study serially and overwrites generated results here. Both assume the local competition directory layout and the original source paths from [source_hashes.json](source_hashes.json). The portable training helper [v7_tools.py](v7_tools.py) only requires NumPy and its tree arrays. The handoff archive excludes the expanded official tensor cache and locally compiled DLLs. Rebuild them with the full run. No script creates a KMB, submits anything or writes into a sibling project.

## Drop-in tree check

Copy [tree_max_followers.npy](tree_max_followers.npy), [tree_min_q.npy](tree_min_q.npy) and [v7_tools.py](v7_tools.py) together. The default arrays target the 11/127/37 checkpoint. Keep the [trees](trees) subdirectory to use B28, R11 or R14.

    from v7_tools import tree, sign_certificate, sign_rewrite, modes, carrier_stiffness
    edges = tree("max_followers")
    assert sign_certificate(edges, J=5).all()
    h, hj = carrier_stiffness(U, W, edges)
    # Re-encode or train angles on these edges before using the following.
    planted, row_sign = sign_rewrite(canonical_words, edges, G_per_address)
    assert ((planted ^ canonical_words) & 63).max() == 0
    m16 = modes(planted, M=16, J=5)
    m32 = modes(planted, M=32, J=5)

Use a canonical signed chart with duplicated sign and fifth payload bit. G_per_address has shape (A,5), and for the M32 compiler it must be constant within each 32-row bank. The two returned mode columns are output rank and low rank. The first row describes the initial payload load. A last partial bank has zero-extended missing mixed entries. The counts do not include building or clearing sign labels. For B28 use `tree("max_followers", "B28")`. Prefix-optimized orders are under `trees/*_prefix2.npy` and `trees/*_prefix3.npy`. Recompute the parity coupling whenever edge order changes.

## Pipeline map

| Stage | Implementation | Primary outputs |
|---|---|---|
| Source checks, checkpoint snapshots, raw tensor | [prepare.py](prepare.py) | [Source hashes](source_hashes.json), inputs, local cache |
| Five-color certificate, C++20 annealing, exact greedy sweep | [full_colors.py](full_colors.py), [trees.cpp](trees.cpp), [search.py](search.py), [polish.py](polish.py) | [Tree arrays](trees), search and polish receipts |
| Exact expectations | [expect.py](expect.py), [moments.cpp](moments.cpp), [stochastic.py](stochastic.py) | [Uniform](expectations.json) and [seven-bit stochastic](expectations_stochastic.json) second moments |
| Integer replay and constraints | [chem.py](chem.py), [trellis.cpp](trellis.cpp), [partition.py](partition.py) | [Chemistry](chemistry.csv), [partition](partition.csv) and [integer tests](tests) |
| Generic products and scheduling | [planes.cpp](planes.cpp), [synth.py](synth.py), [grid.py](grid.py) | [Generic loader ledger](results/constructive.csv) |
| Low-direction search | [pack.cpp](pack.cpp), [pack.py](pack.py), [quad.py](quad.py) | [Packed](results/packed.csv), [quad](results/quad.csv), [saved prototype traces](circuits) |
| Full-pass bounds and falsification | [chains.py](chains.py), [same_order.py](same_order.py), [codesign.py](codesign.py), [prototype_chem.py](prototype_chem.py) | [Common-order cases](results/shared_order.csv), [conditional prices](conditional_passes.csv), [embedded errors](prototype_chem.csv) |
| Independent checks | [verify_prototypes.py](verify_prototypes.py), [audit.py](audit.py) | [Replay](results/prototype_replay.json), [audit](results/audit.json) |
| Summaries | [summary.py](summary.py), [chart.py](chart.py) | [CCX grid](ccx_frontier.csv), [pass costs](pass_comparison.csv), [tree metrics](tree_metrics.csv), [interactive plot](frontier.html) |

## Scope of verification

The official Python modules are imported from the original directory. [prepare.py](prepare.py) calls the original FCIDUMP loader and saves its exact output plus a separate isometric packed target. [chem.py](chem.py) verifies the cache hashes and calls the original evaluator on a memory map. Deterministic two-body errors are also checked by an independent packed calculation. The checker SHA-256 is `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8`.

The circuit files contain a JSON list of primitive gates, compressed with gzip. Gate hashes cover the uncompressed JSON. An NPZ next to each trace contains the two states, any dead edits and the labels. The verifier packs all valid addresses into integers and follows both input orbits. HMR outcomes enter independent phase coefficients. The stored checks include injected wrong data, selection, scratch and conditional phase errors. They certify this gate representation on the specified reachable states. There is no binary serialization or official circuit-verifier result.

Do not reuse the model normalization as an observed λ_eff. [conditional_passes.csv](conditional_passes.csv) records the actual values separately. The auxiliary release controls use their own refitted weights and offsets. Their reported extra errors are relative to the corresponding continuous checkpoint, so comparisons that isolate tree effects use only the fixed-weight rows.
