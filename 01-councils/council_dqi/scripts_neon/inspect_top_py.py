import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    for fn in ['tensor.py', 'coupled.py', 'hoist5.py', 'inverse17.py', 'narrow19.py', 'compact19.py', 'retire_child.py']:
        if fn in z.namelist():
            txt = z.read(fn).decode('utf-8', 'replace')
            print(f"\n{'='*60}\nFILE: {fn} ({len(txt)} chars)\n{'='*60}")
            print(txt[:3000])
    # Also check what files are inside root of source.zip
    print("\n=== TOP-LEVEL .py FILES IN source.zip ===")
    for n in sorted(z.namelist()):
        if '/' not in n and n.endswith('.py'):
            print(" ", n)
