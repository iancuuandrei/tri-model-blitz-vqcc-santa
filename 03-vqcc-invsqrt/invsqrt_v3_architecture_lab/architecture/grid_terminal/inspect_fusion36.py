import sys, os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from pathlib import Path
ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f\architecture\chair\fusion36")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

from build import make
from oracle import config

coef = config("root")
c, data = make(coef, "root")
print(f"Total peak={c.peak}, estimate={data['estimate']:.4f}")
print("\nStage summary:")
for nm, n, pk, f, r in data["stages"]:
    print(f"  {nm:10s}: peak={pk:2d}, fwd={f:7.2f}, rev={r:7.2f}, tot={f+r:7.2f}")
print("\nEndpoint ledger:", data["endpoint"])
print("\nRows in FIVE, LIFT, BM_HEAD, BM, BM_TAIL:")
for idx, row in enumerate(data["rows"]):
    st, tgt, src, cin, free_f, free_r, tf, tr = row
    if st in ("FIVE", "LIFT", "RECOVER", "BM_HEAD", "BM", "BM_TAIL"):
        print(f"  [{idx:2d}] {st:8s} len={len(tgt):2d} free=({free_f},{free_r}) cin={str(cin):4s} fwd={tf:5.2f} rev={tr:6.2f} tot={tf+tr:6.2f}")
