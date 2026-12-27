import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    files = [
        "stack/code/npclose.py",
        "return_pass.py",
        "phase6.py",
        "fused_crt_synthesis.py",
        "converter.py",
        "polarized_gf16_kernels.py",
        "stack/fixed_input/runs/20261119T035200Z-dqi-split-finish/split_finish.py",
    ]
    out = []
    for f in files:
        if f in z.namelist():
            txt = z.read(f).decode('utf-8', 'replace')
            out.append(f"\n{'='*72}\nFILE: {f} ({len(txt)} chars)\n{'='*72}\n{txt}")
        else:
            matches = [n for n in z.namelist() if n.endswith(f)]
            out.append(f"\nMISSING {f}, matches={matches}\n")
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\goldmines3_dump.txt", "w", encoding="utf-8") as fp:
        fp.write("".join(out))
    print("Wrote goldmines3_dump.txt, total lines:", sum(s.count('\n') for s in out))
    for f in files:
        if f in z.namelist():
            print(f"  {f}: {len(z.read(f))} bytes")
