import zipfile, json, csv, io

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(src) as z:
    for fn in ['kernel19.py', 'reduced17.py', 'lift64.py']:
        txt = z.read(fn).decode('utf-8', 'replace')
        print(f"\n{'='*60}\nFILE: {fn} ({len(txt)} chars)\n{'='*60}")
        print(txt[:3000])
    # Also find phase_inverse12.py
    for n in z.namelist():
        if 'phase_inverse12' in n or 'quotient_phase62' in n:
            print("FOUND:", n)
            print(z.read(n).decode('utf-8', 'replace')[:1500])

with zipfile.ZipFile(ev) as z:
    # Check exact fusion_counts.json and charge_paths.csv call totals!
    print("\n=== release/stack/fusion_counts.json ===")
    print(z.read("release/stack/fusion_counts.json").decode('utf-8', 'replace'))
    # Count exact occurrences of lift64 / inverse_twelve_deferred / stream / npclose / phase6 in charge_paths.csv
    rows = list(csv.DictReader(io.StringIO(z.read("release/accounting/charge_paths.csv").decode('utf-8', 'replace'))))
    for kw in ['lift64', 'inverse_twelve_deferred', 'inverse_deferred', 'inverse_closed', 'return_pass.py', 'npclose.py', 'reverse_pair', 'phase6.py', 'phase_inverse_twelve', 'multi_qphase']:
        tot = sum(float(r['charged_static']) for r in rows if kw in r['source_path'])
        cnt = sum(1 for r in rows if kw in r['source_path'])
        print(f"  path contains {kw:25s}: {tot:9.1f} static T ({cnt:3d} paths)")
