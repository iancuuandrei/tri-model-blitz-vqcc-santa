import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
ev  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\evidence.zip"

with zipfile.ZipFile(src) as z:
    # 1. Extract minorcircuit_22187.json terms to plain text for C++ flip-graph
    d = json.loads(z.read("stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"))
    terms = d['terms']
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\paired62_seed.txt", "w") as f:
        f.write(f"{len(terms)}\n")
        for u, v, w in terms:
            f.write(f"{u} {v} {w}\n")
    print(f"Wrote paired62_seed.txt: {len(terms)} terms")
    us = [t[0] for t in terms]; vs = [t[1] for t in terms]; ws = [t[2] for t in terms]
    print(f"  unique u={len(set(us))}, unique v={len(set(vs))}, unique w={len(set(ws))}")

    # 2. Extract emit_source.py, emit_fusion.py, confluent_ext.py, sites.py
    dump = []
    for fn in [
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_source.py",
        "stack/fixed_input/runs/20261118T033800Z-dqi-block-source/emit_fusion.py",
        "stack/code/confluent_ext.py",
        "stack/fixed_input/src/dqi_v8/v8_model.py",
    ]:
        if fn in z.namelist():
            txt = z.read(fn).decode('utf-8', 'replace')
            dump.append(f"\n{'='*72}\nFILE: {fn} ({len(txt)} chars)\n{'='*72}\n{txt}\n")
        else:
            matches = [n for n in z.namelist() if n.endswith(fn.split('/')[-1])]
            dump.append(f"\nMISSING {fn}, matches={matches}\n")
            if matches:
                txt = z.read(matches[0]).decode('utf-8', 'replace')
                dump.append(f"--- {matches[0]} ({len(txt)} chars) ---\n{txt}\n")
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\s2_s3_dump.txt", "w", encoding="utf-8") as f:
        f.write("".join(dump))
    print("Wrote s2_s3_dump.txt, total chars:", sum(len(s) for s in dump))

with zipfile.ZipFile(ev) as z:
    print("\n=== release/accounting/synthesis_slots.csv ===")
    print(z.read("release/accounting/synthesis_slots.csv").decode('utf-8', 'replace')[:3000])
    print("\n=== release/stack/stages.json ===")
    print(z.read("release/stack/stages.json").decode('utf-8', 'replace')[:2500])
