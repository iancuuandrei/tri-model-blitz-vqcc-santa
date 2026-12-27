import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    for fn in ['mode_scan.py', 'ripple22.py', 'neon_kernels.py', 'lift64.py', 'research/wave10/hoist6_pair.py']:
        if fn in z.namelist():
            txt = z.read(fn).decode('utf-8', 'replace')
            print(f"\n{'='*65}\nFILE: {fn} ({len(txt)} chars)\n{'='*65}")
            print(txt[:2500])
