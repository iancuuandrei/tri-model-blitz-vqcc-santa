import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    # Find fused_crt_synthesis.py or synthesis implementation & DQI code support size
    for n in z.namelist():
        if 'synth' in n.lower() or 'forney' in n.lower() or 'chien' in n.lower() or 'split_finish' in n.lower() or 'held_split' in n.lower() or 'held_pencil' in n.lower():
            if 'dependencies/' not in n:
                print("FILE:", n)
    print("\n=== Search for emit_prefix in synthesis ===")
    for n in z.namelist():
        if n.endswith('.py') and 'dependencies/' not in n:
            txt = z.read(n).decode('utf-8', 'replace')
            if 'def emit_prefix' in txt or 'def crt_rows' in txt or 'def direct_cross' in txt or 'class RealPair' in txt:
                print("HIT:", n)
    # Dump held_pencil.py and wherever crt_rows is
    out = []
    for n in z.namelist():
        if n.endswith('.py') and 'dependencies/' not in n:
            txt = z.read(n).decode('utf-8', 'replace')
            if 'def crt_rows' in txt or 'held_pencil' in n or 'held_split_pivots' in n or 'fusion_hook.py' in n:
                out.append(f"\n{'='*72}\nFILE: {n} ({len(txt)} chars)\n{'='*72}\n{txt}\n")
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\exact_synth_s3.txt", "w", encoding="utf-8") as f:
        f.write("".join(out))
    print("Wrote exact_synth_s3.txt, chars:", sum(len(s) for s in out))
