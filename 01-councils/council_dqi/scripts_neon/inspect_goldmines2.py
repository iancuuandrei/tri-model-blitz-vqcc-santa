import zipfile, json

src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    targets = [
        "stack/fixed_input/runs/20261119T020200Z-return-payments/paired_field_tensor.py",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/aligned_wronskian.py",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/minor_circuit_search.py",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/paired_jets.py",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/aligned_native.py",
        "fused_cell.py",
        "stack/code/npclose.py",
        "return_pass.py",
        "phase6.py",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/carry_flip.py",
        "stack/fixed_input/runs/20261119T035200Z-dqi-split-finish/split_finish.py",
    ]
    for t in targets:
        print("="*72)
        print("FILE:", t)
        txt = z.read(t).decode('utf-8', 'replace')
        print(f"(len={len(txt)} chars)")
        print(txt[:3500])
    for jn in [
        "stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json",
        "stack/fixed_input/runs/20261119T020200Z-return-payments/pairex_21990.json",
    ]:
        print("="*72)
        print("JSON:", jn)
        d = json.loads(z.read(jn))
        print("keys:", list(d.keys()) if isinstance(d, dict) else type(d))
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (int, float, str, bool)):
                    print(f"  {k}: {v}")
                elif isinstance(v, list):
                    print(f"  {k}: list len={len(v)}, sample={str(v[:2])[:120]}")
                elif isinstance(v, dict):
                    print(f"  {k}: dict keys={list(v.keys())[:10]}")
