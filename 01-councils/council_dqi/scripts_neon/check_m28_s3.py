import zipfile, json

# 1. Inspect #47 RESULTS.md (M28 S3 gap & splitrisk11)
res_path = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\RESULTS.md"
with open(res_path, encoding='utf-8', errors='replace') as f:
    txt = f.read()
print("=== RESULTS.md (len=%d) ===" % len(txt))
for line in txt.splitlines():
    if any(k in line.lower() for k in ['m28', 'split', 's3', '82,789', '89,097', '900', '304', 'pareto', 'asym', 'npclose', 'reverse_pair', 'hoist']):
        print(" ", line)

ev = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"
with zipfile.ZipFile(ev) as z:
    for n in z.namelist():
        if 'splitrisk' in n or 'jet-alternatives' in n:
            print(f"\n=== EV: {n} ===")
            print(z.read(n).decode('utf-8', 'replace')[:2000])
