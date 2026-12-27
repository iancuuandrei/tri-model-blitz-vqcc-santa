import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    for fn in ['terminal_jet_native.py', 'rank_one_endpoint.py', 'local_lower.py', 'half_search.py', 'gap_kernels.py']:
        matches = [n for n in z.namelist() if n.endswith(fn)]
        for m in matches[:1]:
            txt = z.read(m).decode('utf-8', 'replace')
            print(f"\n{'='*60}\nFILE: {m} ({len(txt)} chars)\n{'='*60}")
            print(txt[:2500])
