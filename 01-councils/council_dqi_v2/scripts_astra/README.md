# Reproduce the blind source audit

Run the scripts **one at a time** from this directory under 64-bit Windows CPython 3.13 with NumPy. The recorded interpreter had NumPy 2.4.4. The inputs live at the standard D drive location. Set DQI_BASE to point at another copy of the same benchmark root. The four paths and SHA-256 pins are in [common.py](common.py). No installed Kickmix, WSL, network or GPU is needed. The Python entry points accept no circuit input.

~~~powershell
$ErrorActionPreference = 'Stop'
foreach ($name in @('project','liveness','algebra','certify','flow','lower','release','post_pairs','contract','borrow','chien','cell','direct','audit_final')) {
    python -uB "$name.py"
    if ($LASTEXITCODE -ne 0) { throw "$name failed" }
}
python -B lookup.py stream --stage converter_return --limit 1
python -B lookup.py 42457
~~~

Each run creates or updates only its own diagnostics under this directory. The source copy in a dedicated temporary subdirectory is removed on exit. The two large intermediates are a compressed, non-executable quantum dependency projection and a list of proposed factor signatures. Raw and lowered views have separate clocks. A raw clock position is neither an official op index nor a released clock position.

1. [project.py](project.py) and [wiremodel.py](wiremodel.py) load the arithmetic modules using the pinned source and a diagnostic-only Python import adapter. The adapter supplies the four normalized configuration switches and skips the old native runtime inventory checks. No verification result comes from that loader. The final serializer is excluded. It records allocation, release, conditions, quantum read/write dependencies, measurement and call boundaries. It does not record enough information to run a decoder.
2. [liveness.py](liveness.py) constructs exact structural access masks, the source free pool and a first-touch to reset occupancy model. A source free is accepted as a lifetime endpoint. A measurement inside a classical conditional does not end an unconditional lifetime. Ranges are inclusive. Hex masks use bit 0 for q0.
3. [algebra.py](algebra.py) proposes reuses. [certify.py](certify.py) proves the candidates with bit-vector normal forms and measures consecutive products. [flow.py](flow.py) tests affine movement, phase-only destinations and capacity under arbitrary host migration.
4. [lower.py](lower.py) injects only the source dependency adapters for the jet macros and the two terminal passes. The temporary view contains dummy classical fields. It compares all 351 extraction proposals with the archived proposal sequence and transfers only the five certified choices. [release.py](release.py) repeats the screens on the resulting dependency stream. [post_pairs.py](post_pairs.py) rechecks adjacent calls using actual remaining ranks.
5. [contract.py](contract.py) independently evaluates the numerical contract without importing the verifier. [borrow.py](borrow.py), [chien.py](chien.py), [cell.py](cell.py) and [direct.py](direct.py) test the separate constructions. [audit_final.py](audit_final.py) checks the released counts, every syndrome and stage-state complement, and the score arithmetic. It writes [checked.json](measurements/checked.json).
6. [lookup.py](lookup.py) joins the source and released views. [calls.tsv](measurements/calls.tsv) includes nested functions, so summing inclusive T counts would double count. The id namespace below 1,000,000 denotes source invocations. IDs 1,000,000 through 1,000,007 refer to replacement macros. IDs starting at 2,000,000 are whole scopes. [blocks.tsv](measurements/release/blocks.tsv) breaks the replacement macros into three products apiece under IDs starting at 3,000,000. The 92 original calls absorbed by the eight replacements are listed in [skipped_calls.json](measurements/release/skipped_calls.json).

The released masks describe physical gate accesses. For a sustained loan check that the host is allocated and stays in the same lifetime. The source file [masks.tsv.gz](measurements/masks.tsv.gz) separates these conditions. A qubit that is idle during a call can be entangled with the active operands. Every borrower must restore it with no residual phase depending on the borrowed input.

The Windows wrapper pins one logical processor, requests one library thread, limits per-process committed memory to 154 MiB and checks peak working set. Its measured high-water marks are separate from the archived native build's resource claims. Run the scripts separately so the job and lifetime measurements correspond to a single diagnostic.
