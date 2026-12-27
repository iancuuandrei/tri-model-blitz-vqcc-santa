import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    print("=== research/ files ===")
    for n in sorted(z.namelist()):
        if 'research/' in n:
            print(" ", n)
    print("\n=== research/wave10/hoist6_pair.py FULL ===")
    print(z.read("research/wave10/hoist6_pair.py").decode('utf-8', 'replace'))
    print("\n=== narrow19.py FULL ===")
    print(z.read("narrow19.py").decode('utf-8', 'replace'))
