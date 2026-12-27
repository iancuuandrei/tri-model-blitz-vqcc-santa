import zipfile, sys, io, random

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    print("=== tensor.py full ===")
    print(z.read("tensor.py").decode('utf-8', 'replace'))
    print("\n=== gauge_prefix / gauge_return search ===")
    for n in z.namelist():
        if n.endswith('.py') and 'dependencies/' not in n:
            txt = z.read(n).decode('utf-8', 'replace')
            if 'def gauge_prefix' in txt or 'def gauge_return' in txt:
                print("GAUGE FILE:", n)
                idx = txt.index('def gauge_prefix')
                print(txt[max(0, idx-200):idx+2000])
    print("\n=== trace_scan.py ===")
    if "trace_scan.py" in z.namelist():
        print(z.read("trace_scan.py").decode('utf-8', 'replace')[:2500])
