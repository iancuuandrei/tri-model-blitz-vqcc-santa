# Quantum 2026 v155: isr generator source (private)

Rebuilds the v155 isr member(s) from this archive alone: candidate `isr/772_isr_769_dial_w8/official_a`.
Run `python -B build.py OUTDIR`; every file in `SHA256SUMS` must match. Needs Python 3.13 and numpy.

## Lineage, original builder first

1. Danish Ali / team ThemBones: the ISR generator (VQCC ThemBones milestone generators, Apache-2.0), run end to end
2. Syed Asad Ali: original v12/v13 inverse-square-root builder (Apache-2.0), which the ThemBones generator forks
3. Credited by ThemBones: manwithacat (Hedge Wizardry HW-26/HW-27), boristown (qccscope), jeffemerson (AND merge), asteriospanoras and hayatohikawa (angle re-solve)
4. Quantum 2026: own phase form for the unpublished digit, affine last DIV2 carry, phase-dial rewrite, angle refit; build and packaging

## Contents

- `repo/experiments/isr/iterations/772_isr_769_dial_w8/package/`: the coordinator's handoff package (q2026-handoff-v1); its `RECIPE.json` lists every build file and repository input with its SHA-256, from a traced build.
- `repo/...`: every repository file the traced build read (same paths as in the repository).
- `build.py` + `BUILD.json`: the generic entry point; `MANIFEST.json`: every archived file and where it came from.

## Files that are not ours

`repo/host_provided/` holds competition files, used under the competition terms. Public inputs keep their own licence files (listed in the lineage above).
