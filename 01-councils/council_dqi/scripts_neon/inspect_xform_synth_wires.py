import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(ev) as z:
    for n in z.namelist():
        if any(k in n.lower() for k in ['wire', 'stage', 'fusion_counts', 'synthesis_slots', 'converter-asym', 'extract-asym', 'charged-stages']):
            print("EV:", n)
    print("\n=== wires.json ===")
    for n in z.namelist():
        if n.endswith('wires.json'):
            print(z.read(n).decode('utf-8', 'replace')[:3000])
    print("\n=== charged-stages.csv ===")
    for n in z.namelist():
        if 'charged-stages' in n:
            print(z.read(n).decode('utf-8', 'replace')[:3000])
    print("\n=== converter-asymmetry.csv ===")
    for n in z.namelist():
        if 'converter-asym' in n:
            print(z.read(n).decode('utf-8', 'replace')[:3000])
    print("\n=== extract-asymmetry.csv ===")
    for n in z.namelist():
        if 'extract-asym' in n:
            print(z.read(n).decode('utf-8', 'replace')[:3000])

with zipfile.ZipFile(src) as z:
    print("\n=== Searching for def xform, def fwalk, def direct_cross, def pass_e, jb186 ===")
    for n in z.namelist():
        if n.endswith('.py') and 'dependencies/' not in n:
            txt = z.read(n).decode('utf-8', 'replace')
            hits = [k for k in ['def xform(', 'def fwalk(', 'def direct_cross(', 'def xform3_polarized(', 'def pass_e(', 'jb186', 'def pa_forward(', 'synthesis_slots', 'def synthesize('] if k in txt]
            if hits:
                print(f"  {n}: {hits}")
