import zipfile, csv, io

ev = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"
with zipfile.ZipFile(ev) as z:
    txt = z.read("release/accounting/charge_paths.csv").decode('utf-8', 'replace')
    rows = list(csv.DictReader(io.StringIO(txt)))
    print(f"Total rows in charge_paths.csv: {len(rows)}")
    print("Columns:", list(rows[0].keys()))
    print("\n=== EXTRACT & EXTRACT_RETURN PATHS (top 40 by charged_static) ===")
    ext_rows = [r for r in rows if r.get('stage', '') in ('extract', 'extract_return') or 'extract' in str(r)]
    # Sort by int(charged_static)
    col = 'charged_static' if 'charged_static' in rows[0] else list(rows[0].keys())[-1]
    ext_rows.sort(key=lambda r: float(r[col]), reverse=True)
    for r in ext_rows[:45]:
        print(f"  {r.get('stage','?'):15s} {float(r[col]):8.1f}  {r.get('source_path','')}")
    print("\n=== CONVERTER & CONVERTER_RETURN PATHS (top 35) ===")
    conv_rows = [r for r in rows if 'converter' in str(r.get('stage',''))]
    conv_rows.sort(key=lambda r: float(r[col]), reverse=True)
    for r in conv_rows[:35]:
        print(f"  {r.get('stage','?'):17s} {float(r[col]):8.1f}  {r.get('source_path','')}")
