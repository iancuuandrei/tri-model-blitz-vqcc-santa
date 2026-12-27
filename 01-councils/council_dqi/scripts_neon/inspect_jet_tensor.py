import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    for name in ['terminal_jet_tensor.py', 'reduced17.py', 'inverse17.py', 'order11.py']:
        matches = [n for n in z.namelist() if n.endswith(name)]
        for m in matches[:1]:
            txt = z.read(m).decode('utf-8', 'replace')
            print(f"\n{'='*65}\nFILE: {m} ({len(txt)} chars)\n{'='*65}")
            print(txt[:3500])
