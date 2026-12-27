import zipfile

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    # Find where npclose / emit_closing / synthesis is implemented
    print("=== Files mentioning emit_closing or npclose or held_pencil or direct_cross ===")
    for n in z.namelist():
        if n.endswith('.py') and 'dependencies/' not in n:
            txt = z.read(n).decode('utf-8', 'replace')
            if any(k in txt for k in ['def direct_cross', 'def synthesize', 'emit_closing(', 'def synthesis_return', 'def synthesis(', 'closing_with_case1(']):
                print(" ", n)
    out = []
    for key in ['held_pencil.py', 'held_phase_splice.py', 'direct_cross', 'v12', 'synthesis']:
        for n in z.namelist():
            if n.endswith('.py') and key in n.lower() and 'dependencies/' not in n:
                txt = z.read(n).decode('utf-8', 'replace')
                out.append(f"\n{'='*72}\nFILE: {n} ({len(txt)} chars)\n{'='*72}\n{txt[:4500]}\n")
    with open(r"D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_neon\synth_and_cross.txt", "w", encoding="utf-8") as f:
        f.write("".join(out))
    print("Wrote synth_and_cross.txt, chars:", sum(len(s) for s in out))
