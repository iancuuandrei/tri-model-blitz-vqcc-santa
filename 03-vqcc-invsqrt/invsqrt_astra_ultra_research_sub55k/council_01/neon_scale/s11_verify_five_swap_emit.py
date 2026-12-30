# SPDX-License-Identifier: Apache-2.0
"""Copy key12 into neon_scale/verify_five_swap/, apply chair's FIVE row-1/3 swap
(fold_maj_a <-> fold_maj_abz), emit full circuit, and produce clean unified patches
(five_row1_row3_swap.patch and div1_recycled_g_proto.patch)."""
import os, sys, shutil, difflib, hashlib
from pathlib import Path

BASE = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k")
NS = BASE / "council_01" / "neon_scale"
SRC = BASE / "work" / "key12"
DST = NS / "verify_five_swap"


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def main():
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for item in SRC.iterdir():
        if item.is_dir() and item.name in ("vendor", "LICENSES"):
            shutil.copytree(item, DST / item.name, ignore=shutil.ignore_patterns("__pycache__"))
        elif item.is_file() and (item.suffix == ".py" or item.name in ("NOTICE", "LICENSE", "README.md")):
            shutil.copyfile(item, DST / item.name)
    (DST / "tmp").mkdir(exist_ok=True)
    (DST / "output").mkdir(exist_ok=True)

    # Apply chair's exact fold_maj_a <-> fold_maj_abz swap between row 3 and row 1 in folded.py
    orig_folded = (SRC / "folded.py").read_text(encoding="utf-8")
    old_block = """    ma_w=fold_maj_a()
    run_row(3,ma_w)
    fold_maj_a(ma_w,erase=True)

    carry+=c.alloc()
    mb_w=fold_maj_b()
    run_row(2,mb_w)
    fold_maj_b(mb_w,erase=True)

    mabz_w=fold_maj_abz()
    run_row(1,mabz_w)
    fold_maj_abz(mabz_w,erase=True)"""

    new_block = """    mabz_w=fold_maj_abz()
    run_row(3,mabz_w)
    fold_maj_abz(mabz_w,erase=True)

    carry+=c.alloc()
    mb_w=fold_maj_b()
    run_row(2,mb_w)
    fold_maj_b(mb_w,erase=True)

    ma_w=fold_maj_a()
    run_row(1,ma_w)
    fold_maj_a(ma_w,erase=True)"""

    assert old_block in orig_folded, "Expected block not found in folded.py"
    new_folded = orig_folded.replace(old_block, new_block, 1)
    (DST / "folded.py").write_text(new_folded, encoding="utf-8", newline="\n")

    diff = "".join(difflib.unified_diff(
        orig_folded.splitlines(keepends=True),
        new_folded.splitlines(keepends=True),
        fromfile="a/folded.py",
        tofile="b/folded.py",
    ))
    patch_path = NS / "five_row1_row3_swap.patch"
    patch_path.write_text(diff, encoding="utf-8", newline="\n")
    print(f"Wrote {patch_path} ({len(diff)} bytes, sha256={sha256_text(diff)})")

    # Also generate isolated DIV1 recycled-g prototype patch against key12/front.py
    orig_front = (SRC / "front.py").read_text(encoding="utf-8")
    new_front = orig_front
    # Patch signature div1(c, delta, v, g_wire=None) so when g_wire is supplied, r[-3] recycles g_wire
    # (saving 3.50 T net after affine_erase: 321.50 -> 318.00 T).
    new_front = new_front.replace("def div1(c, delta, v):", "def div1(c, delta, v, g_wire=None):", 1)
    old_j6 = """        elif j == 6:
            pos6 = len(c.ops)
            d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4]):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                c.xor(tgt[0], ONE, s5, s4, a); c.free_([tgt[0]])
                NW.game_add(c, bits[1:], tgt[1:], c1, {k-1:m for k,m in d6.items() if k>1}, len(c.free),
                            settle_inner=(cross, cin, s5, s4))
                c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, s5, s4, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)"""
    new_j6 = """        elif j == 6:
            pos6 = len(c.ops)
            d6 = NW.fwd(c, bits, tgt, cin)
            def undo_div1_j6(bits=bits, tgt=tgt, cin=cin, d6=d6, a=a, s5=sig[5], s4=sig[4], keep_r3=(g_wire is not None)):
                c.flip(tgt)
                NW._xor_src(c, bits[0], tgt[0]); NW._xor_lit(c, NW._lit(cin), tgt[0])
                c1 = _compute_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), d6.get(1))
                if not keep_r3:
                    c.xor(tgt[0], ONE, s5, s4, a); c.free_([tgt[0]])
                NW.game_add(c, bits[1:], tgt[1:], c1, {k-1:m for k,m in d6.items() if k>1}, len(c.free),
                            settle_inner=(cross, cin, s5, s4))
                if not keep_r3:
                    c.reclaim([tgt[0]]); c.xor(tgt[0], ONE, s5, s4, a)
                _erase_s_carry(c, NW, bits[0], tgt[0], NW._lit(cin), c1)
                c.flip(tgt)"""
    assert old_j6 in new_front
    new_front = new_front.replace(old_j6, new_j6, 1)
    old_alloc6 = """        if j == 6:
            r[-3] = c.alloc()[0]
            c.xor(r[-3], ONE, sig[5], sig[4])"""
    new_alloc6 = """        if j == 6:
            r[-3] = g_wire if g_wire is not None else c.alloc()[0]
            c.xor(r[-3], ONE, sig[5], sig[4])"""
    assert old_alloc6 in new_front
    new_front = new_front.replace(old_alloc6, new_alloc6, 1)
    old_b14 = """            if j>14:
                carry=c.and_compute(bits[0],low[0])
                c.cx(cb,carry)
                c.xor(low[1],bits[1],carry)
            else:
                carry=None
                c.ccx(bits[0],low[0],low[1])
                c.xor(low[1],bits[1],cb)"""
    new_b14 = """            if j>14 or g_wire is not None:
                carry=c.and_compute(bits[0],low[0])
                c.cx(cb,carry)
                c.xor(low[1],bits[1],carry)
            else:
                carry=None
                c.ccx(bits[0],low[0],low[1])
                c.xor(low[1],bits[1],cb)"""
    assert old_b14 in new_front
    new_front = new_front.replace(old_b14, new_b14, 1)
    diff_f = "".join(difflib.unified_diff(
        orig_front.splitlines(keepends=True),
        new_front.splitlines(keepends=True),
        fromfile="a/front.py",
        tofile="b/front.py",
    ))
    pf = NS / "div1_recycled_g_proto.patch"
    pf.write_text(diff_f, encoding="utf-8", newline="\n")
    print(f"Wrote {pf} ({len(diff_f)} bytes, sha256={sha256_text(diff_f)})")


if __name__ == "__main__":
    main()
