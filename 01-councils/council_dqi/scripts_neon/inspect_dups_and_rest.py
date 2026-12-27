import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(src) as z:
    for fn in [
        "pair67.py",
        "stack/code/multi_qphase.py",
        "stack/code/norm_division.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_finish_member.py",
        "polarized_gf16_kernels.py",
    ]:
        if fn in z.namelist():
            txt = z.read(fn).decode('utf-8', 'replace')
            print(f"\n{'='*70}\nFILE: {fn} ({len(txt)} chars)\n{'='*70}")
            if fn == "polarized_gf16_kernels.py":
                # Print section headers and hoist_block4_opt
                for line_no, line in enumerate(txt.splitlines(), 1):
                    if line.startswith('# STRIKE') or line.startswith('def ') or 'hoist_block4' in line:
                        print(f"  L{line_no}: {line}")
            else:
                print(txt[:4500])

with zipfile.ZipFile(ev) as z:
    props = z.read("release/cache11/proposals.txt").decode('utf-8', 'replace').splitlines()
    print(f"\n=== proposals.txt total lines: {len(props)} ===")
    # Group by (stage, approximate op range)
    from collections import Counter
    buckets = Counter()
    for line in props:
        parts = line.split()
        st, j, i = parts[0], int(parts[1]), int(parts[2])
        buckets[(st, j // 10000, i // 10000)] += 1
    for k, v in sorted(buckets.items()):
        print(f"  {k}: {v} duplicate CCXs")
