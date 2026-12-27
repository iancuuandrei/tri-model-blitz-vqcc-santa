import sys, kickmix as km
src, dst = sys.argv[1], sys.argv[2]
c = km.Circuit.from_file(src, format="kmx")
c.to_file(dst, format="kmb")
print(f"Converted {src} -> {dst}: qubits={c.num_qubits}, ops={len(c)}", flush=True)
