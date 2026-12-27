import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(src) as z:
    for fn in ['head_experiments.py', 'hoist5.py', 'hoist_pa.py', 'stack/code/multi_qphase.py', 'stack/code/norm_division.py', 'pair67.py']:
        if fn in z.namelist():
            txt = z.read(fn).decode('utf-8', 'replace')
            print(f"\n{'='*60}\nFILE: {fn} ({len(txt)} chars)\n{'='*60}")
            print(txt[:2500])

with zipfile.ZipFile(ev) as z:
    for n in z.namelist():
        if 'cache11' in n and 'release' in n:
            print(f"\n=== EV: {n} ===")
            print(z.read(n).decode('utf-8', 'replace')[:2000])
