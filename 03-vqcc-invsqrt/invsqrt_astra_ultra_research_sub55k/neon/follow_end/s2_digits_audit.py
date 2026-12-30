import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys
import time
from pathlib import Path

ROOT_PARENT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
sys.path.insert(0, str(ROOT_PARENT / "research"))
import guard

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\neon\follow_end\base")
sys.path.insert(0, str(BASE))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from numeric import M
import formulae as F
import invsqrt_fw_chiprog as CP

def eval_prog(prog, xs_bits):
    """Evaluate a formulae.py @graph dict on array of input bits (shape (N,) each)."""
    vals = [b.copy() for b in xs_bits]
    for g in prog["gates"]:
        L = np.zeros_like(vals[0])
        for i in g["left"]:
            if i < 0: L ^= 1
            else: L ^= vals[i]
        R = np.zeros_like(vals[0])
        for i in g["right"]:
            if i < 0: R ^= 1
            else: R ^= vals[i]
        vals.append(L & R)
    out = np.zeros_like(vals[0])
    for i in prog["outputs"][0]:
        if i < 0: out ^= 1
        else: out ^= vals[i]
    return out

def main():
    t0 = time.time()
    # Collect exact care set across ALL 3,133,452 inputs in chunks (bounded RAM!)
    # Variables of interest:
    # q21, q20, q19, q18, q17 (= bits 6,5,4,3,2 of v = q_in - 128), and w20, w21, w22, w23, w24, w25 (= bits 19..24 of y)!
    # Wait: let's check exact mapping in endpoint.py!
    # endpoint.py:
    #   word = reg[2:]  -> word[0..20] = w1..w21, word[21] = w22, z = w23, w = w24, M[0] = w25
    #   v = [q15, q16, q17, q18, q19, q20, q21]  (7 bits of v = q_in - 128!)
    #   M = v[::-1] = [q21, q20, q19, q18, q17, q16, q15]
    # Pack the 11-bit tuple (q21, q20, q19, q18, q17, w20, w21, w22, w23, w24, w25) -> only 2048 possible states!!
    # Let's verify exact consistency with formulae.py across all 3,133,452 inputs!
    seen = np.zeros(1 << 11, dtype=np.uint8)
    seen_full = set()  # include q16, q15, w19 too? Let's check 11 bits first!
    h_cor = correction()
    N = 3133452
    CHUNK = 262144
    for lo in range(1, N + 1, CHUNK):
        x = np.arange(lo, min(lo + CHUNK, N + 1), dtype=np.int64)
        k_route, q_in, P_v, D_in, _ = adjust_pre_div2(x)
        u = 2 * P_v + h_cor[(P_v >> 7) + 2048]
        y, _ = adjusted(q_in, u, k_route)
        v = q_in - 128
        q17 = (v >> 2) & 1
        q18 = (v >> 3) & 1
        q19 = (v >> 4) & 1
        q20 = (v >> 5) & 1
        q21 = (v >> 6) & 1
        w20 = (y >> 19) & 1
        w21 = (y >> 20) & 1
        w22 = (y >> 21) & 1
        w23 = (y >> 22) & 1
        w24 = (y >> 23) & 1
        w25 = (y >> 24) & 1
        code = (
            q17 | (q18 << 1) | (q19 << 2) | (q20 << 3) | (q21 << 4)
            | (w20 << 5) | (w21 << 6) | (w22 << 7) | (w23 << 8) | (w24 << 9) | (w25 << 10)
        )
        seen[code] = 1
    states = np.flatnonzero(seen)
    print(f"Scanned all {N} inputs in {time.time()-t0:.1f}s")
    print(f"Unique 11-bit tuples (q17..q21, w20..w25): {len(states)} / 2048")

    # Unpack the unique states
    bits = {
        "q17": (states >> 0) & 1,
        "q18": (states >> 1) & 1,
        "q19": (states >> 2) & 1,
        "q20": (states >> 3) & 1,
        "q21": (states >> 4) & 1,
        "w20": (states >> 5) & 1,
        "w21": (states >> 6) & 1,
        "w22": (states >> 7) & 1,
        "w23": (states >> 8) & 1,
        "w24": (states >> 9) & 1,
        "w25": (states >> 10) & 1,
    }

    # Verify all existing formulae!
    for nm, out_nm in [("w23", "w23"), ("w24b", "w24"), ("q18", "q18"), ("q19", "q19"), ("q20", "q20")]:
        prog = getattr(F, nm)
        pred = eval_prog(prog, [bits[k] for k in prog["inputs"]])
        assert np.array_equal(pred, bits[out_nm]), f"{nm} mismatch!"
        # Also count unique input tuples for this function!
        inp_code = np.zeros(len(states), dtype=np.int64)
        for i, k in enumerate(prog["inputs"]):
            inp_code |= bits[k] << i
        uniq_in = len(set(inp_code.tolist()))
        print(f"  {nm:5s} ({len(prog['inputs'])} inputs, {len(prog['gates'])} gates): {uniq_in} / {1<<len(prog['inputs'])} unique care-set inputs")
    # Check w25 = 1 ^ q21 ^ (q20 & w24)
    assert np.array_equal(1 ^ bits["q21"] ^ (bits["q20"] & bits["w24"]), bits["w25"])
    print("  w25 = 1 ^ q21 ^ (q20 & w24): EXACT")

    # === CHECK FUNCTIONAL DEPENDENCIES (ALL POSSIBLE REORDERINGS & CARE-SET FUNCTIONS!) ===
    print("\n=== FUNCTIONAL DEPENDENCY CHECK FOR RESTORE ORDERINGS ===")
    def is_determined(in_names, out_name):
        tbl = {}
        for i in range(len(states)):
            key = tuple(int(bits[k][i]) for k in in_names)
            val = int(bits[out_name][i])
            if key in tbl and tbl[key] != val:
                return False, 0
            tbl[key] = val
        return True, len(tbl)

    # Check what determines q18, q19, q20, q21!
    for tgt in ["q18", "q19", "q20", "q21"]:
        for ins in [
            ["w22", "w23", "w24", "w25"],
            ["w21", "w22", "w23", "w24", "w25"],
            ["w20", "w21", "w22", "w23", "w24", "w25"],
            ["q17", "w20", "w21", "w22", "w23", "w24", "w25"],
            ["q17", "w21", "w22", "w23", "w24", "w25"],
            ["q17", "w20", "w21", "w23", "w24", "w25"],
            ["q18", "w23", "w24", "w25"],
            ["q18", "w21", "w23", "w24", "w25"],
            ["q18", "w21", "w22", "w23", "w24", "w25"],
            ["q19", "w22", "w23", "w24", "w25"],
            ["q19", "w21", "w22", "w23", "w24", "w25"],
            ["q19", "q17", "w20", "w21", "w22", "w23", "w24", "w25"],
            ["q20", "w22", "w23", "w24", "w25"],
            ["q20", "q17", "w20", "w21", "w22", "w23", "w24", "w25"],
            ["q20", "q18", "w21", "w22", "w23", "w24", "w25"],
            ["q20", "q18", "w21", "w23", "w24", "w25"],
            ["q20", "q19", "q17", "w20", "w21", "w22", "w23", "w24", "w25"],
            ["q20", "q19", "q17", "w20", "w21", "w23", "w24", "w25"],
        ]:
            if tgt in ins:
                continue
            ok, sz = is_determined(ins, tgt)
            if ok:
                print(f"  {tgt} IS determined by {ins} (care set {sz}/{1<<len(ins)})")

    # === CHECK EXISTING FORMULAE ANF DEGREE & QUADRATIC RANK ON CARE SET ===
    print("\n=== CHECK CHIPROG SCHEDULES FOR EXISTING FORMULAE AT BUDGETS 1, 2, 3 ===")
    for nm in ["w23", "w24b", "q18", "q19", "q20"]:
        prog = getattr(F, nm)
        n_in = len(prog["inputs"])
        for b in (1, 2, 3):
            s_acc = CP.schedule_acc(prog, n_in, b)
            s_reg = CP.schedule(prog, n_in, b)
            print(f"  {nm:5s} (budget={b}): schedule_acc={s_acc[0] if s_acc else None}, schedule={s_reg[0] if s_reg else None}")

    # === CHECK DEGREE & LINEARITY / QUADRATIC RANK OF q18, q19, q20, w23, w24b ON CARE SET! ===
    from prefix import solve as gf2_solve
    def pack(v):
        return int.from_bytes(np.packbits(v.astype(np.uint8), bitorder="little"), "little")

    def check_quad(in_names, out_name):
        # Deduplicate care set
        seen_k = {}
        rows = []
        ys = []
        for i in range(len(states)):
            key = tuple(int(bits[k][i]) for k in in_names)
            val = int(bits[out_name][i])
            if key in seen_k:
                assert seen_k[key] == val
                continue
            seen_k[key] = val
            rows.append(key)
            ys.append(val)
        M = np.array(rows, dtype=np.int64)
        y = np.array(ys, dtype=np.int64)
        n_in = M.shape[1]
        # Test degree 1 (affine) and degree 2 (quadratic)!
        cols1 = [pack(np.ones(len(y), dtype=np.int64))] + [pack(M[:, j]) for j in range(n_in)]
        sol1 = gf2_solve(cols1, pack(y))
        cols2 = cols1 + [pack(M[:, i] & M[:, j]) for i in range(n_in) for j in range(i + 1, n_in)]
        sol2 = gf2_solve(cols2, pack(y))
        # Also test degree 3!
        cols3 = cols2 + [pack(M[:, i] & M[:, j] & M[:, k]) for i in range(n_in) for j in range(i + 1, n_in) for k in range(j + 1, n_in)]
        sol3 = gf2_solve(cols3, pack(y))
        print(f"  {out_name}({','.join(in_names)}) [care={len(y)}/{1<<n_in}]: deg1={sol1 is not None}, deg2={sol2 is not None}, deg3={sol3 is not None}")

    print("\n=== ALGEBRAIC DEGREES ON EXACT CARE SET ===")
    check_quad(["q21", "q20", "q19", "q18", "q17", "w22"], "w23")
    check_quad(["q21", "q20", "q19", "w22", "w23"], "w24")
    check_quad(["q17", "w20", "w21", "w22", "w23", "w24", "w25"], "q18")
    check_quad(["q18", "w21", "w22", "w23", "w24", "w25"], "q19")
    check_quad(["q18", "q19", "w23", "w24", "w25"], "q20")
    # Also check alternative inputs!
    check_quad(["q17", "w20", "w21", "w22", "w23", "w24", "w25"], "q19")
    check_quad(["q17", "w20", "w21", "w22", "w23", "w24", "w25"], "q20")
    check_quad(["q18", "q20", "w21", "w22", "w23", "w24", "w25"], "q19")

if __name__ == "__main__":
    main()
