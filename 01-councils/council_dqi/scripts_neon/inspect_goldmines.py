import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(src) as z:
    names = z.namelist()
    print("=== MATCHING FILES IN source.zip ===")
    for n in names:
        if any(k in n.lower() for k in ['minor', 'pair', 'align', 'cache11', 'npclose', 'fused_crt', 'service_bound', 'split_finish', 'fused_cell', 'return_pass', 'phase6', 'carry_flip', 'multi_qphase', 'stream220', 'xform3']):
            print(" ", n)
    print("\n=== SERVICE_BOUND.md ===")
    for n in names:
        if 'service_bound' in n.lower():
            print(z.read(n).decode('utf-8', 'replace')[:4000])
    print("\n=== npclose.py ===")
    for n in names:
        if n.endswith('npclose.py'):
            print(f"--- {n} ---")
            print(z.read(n).decode('utf-8', 'replace')[:5000])
    print("\n=== cache11 files ===")
    for n in names:
        if 'cache11' in n.lower() and (n.endswith('.py') or n.endswith('.rs')):
            print(f"--- {n} ---")
            print(z.read(n).decode('utf-8', 'replace')[:4000])
