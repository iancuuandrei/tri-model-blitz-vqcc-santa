# SPDX-License-Identifier: Apache-2.0
"""Build, stitch, post-optimize, and audit the complete Q35 zero-LUT j6_1 L=7 InvSqrt circuit:
  - Frontend: j61_front_opt.kmx (761.75 T, peak 35, 6 clean wires)
  - Middle:   FIVE (K10_ex_nh5_off119 v4, 177.25 T) + LIFT_nocap (77.25 T) = 254.50 T (peak 35, 6->3->5 clean)
  - Backend:  o35_end_K10_ex_nh5_off119.kmx (500.50 T, peak 35, 5 clean wires)
  - Output:   architecture/o35_l7_mid/invsqrt_l7_q35.{kmx,kmb} (plus mid_l7_k10.kmx)
"""
import os, sys, json, re, hashlib, time, itertools
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl_default = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl_default):
        os.environ["QHDL_SCRIPTS"] = _qhdl_default
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNCIL = ROOT / "architecture" / "council58"
SKIP = COUNCIL / "skip"
CURVE = ROOT / "architecture" / "o35_curve"
SHORT = ROOT / "architecture" / "neon58_short"
LIFT_REF = ROOT / "architecture" / "o35_lift"
FUSED_REF = ROOT / "architecture" / "o35_fused"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SKIP, SHORT, CURVE, LIFT_REF, FUSED_REF, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import core
from core import K
from audit_cost import count as audit_kmx
from binary import encode as kmb_encode
from branches import proof_batch, B
from verify_full_domain_taps import load_front_db
from five_l7_k10 import build_five_l7_k10_7_3
from lift_l7_7_3_nocap import build_lift_l7_7_3_nocap

TOK = re.compile(r"\b([qb])(\d+)\b")


def remap_lines(lines, wire, base):
    assert sorted(wire) == list(range(35))
    def edit(m):
        tag, i = m.groups()
        return tag + str(wire[int(i)] if tag == "q" else base + int(i))
    return [TOK.sub(edit, l) for l in lines]


def meas_width(lines):
    return max([-1] + [int(i) for l in lines for i in re.findall(r"\bb(\d+)\b", l)]) + 1


def load_j61_front_local():
    f_kmx = CURVE / "j61_front_opt.kmx"
    res = json.loads((CURVE / "results.json").read_text())
    f_info = res["j61_front_opt"]["u5_front"]
    f_lines = f_kmx.read_text().splitlines()
    f_meta = dict(
        split_op=f_info["split_op"],
        P=f_info["P"],
        v=f_info["v"],
        k=f_info["k"],
        free=f_info["free"],
        products=f_info["total_products"],
        sha256=hashlib.sha256(f_kmx.read_bytes()).hexdigest(),
    )
    return f_lines, f_meta


def build_mid_tape():
    """Build combined P -> U mid_tape = FIVE (K10 v4) + LIFT_nocap (peak 35, 6->3->5 clean)."""
    c = core.Tape(35)
    c.reclaim(range(22, 29))  # 0..19=P (L=0..6, T=7..19), 20..25=v, 26..28=k, 29..34=6 clean free!
    L_w = list(range(7))
    T_w = list(range(7, 20))
    five_prof = []
    lift_prof = []
    carry = build_five_l7_k10_7_3(c, L_w, T_w, profile=five_prof, smart_fixup=True)
    assert len(c.free) == 3, f"Expected 3 free wires after FIVE, got {len(c.free)}"
    i_lift = len(c.ops)
    c.tag("LIFT")
    U_wires = build_lift_l7_7_3_nocap(c, L_w, carry, T_w, profile=lift_prof)
    assert len(c.free) == 5, f"Expected 5 free wires after LIFT, got {len(c.free)}"
    assert c.peak == 35, f"Expected peak 35, got {c.peak}"
    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    five_fwd = c.toffolis_exp(fwd_ops[:i_lift])
    lift_fwd = c.toffolis_exp(fwd_ops[i_lift:])
    five_rev = c.toffolis_exp(c.rev(fwd_ops[:i_lift]))
    lift_rev = c.toffolis_exp(c.rev(fwd_ops[i_lift:]))
    meta = dict(
        peak=c.peak,
        five_fwd=five_fwd, five_rev=five_rev, five_total=five_fwd + five_rev,
        lift_fwd=lift_fwd, lift_rev=lift_rev, lift_total=lift_fwd + lift_rev,
        mid_fwd=five_fwd + lift_fwd, mid_rev=five_rev + lift_rev,
        mid_total=five_fwd + five_rev + lift_fwd + lift_rev,
        U_wires=U_wires,
        free_out=list(c.free),
        five_prof=five_prof,
        lift_prof=lift_prof,
    )
    return c, U_wires, meta


def verify_mid_exhaustive(c, U_wires, meta):
    """Verify combined mid_tape on ALL 799,352 legal Ps: K.Sim (3 seeds), audit_cost, ALL 16-branch proof_batch."""
    t0 = time.perf_counter()
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H_k10 = np.load(HERE / "H_K10_ex_nh5_off119.npy")
    fpar = np.load(HERE / "fpar_K10_ex_nh5_off119.npy")
    T_v = p7 >> 7; L_v = p7 & 127
    U_exp = 2 * p7 + fpar[T_v + 4096]
    C_v = (L_v + H_k10[T_v + 4096]) >> 7

    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    ix_edge = np.r_[np.flatnonzero(C_v == -1), np.flatnonzero(C_v == 32)]
    ix_test = np.unique(np.r_[np.arange(0, len(p7), 12), ix_edge])
    for seed in (101, 202, 303):
        sim = K.Sim(len(ix_test), 35, seed=seed)
        sim.set_word(range(20), p7[ix_test])
        sim.set_word(range(20, 29), (p7[ix_test] * 617 + 37) & 511)
        init_q = sim.q.copy()
        sim.run(fwd_ops)
        got_U = sim.get_word(U_wires, True)
        assert np.array_equal(got_U, U_exp[ix_test]), "Combined mid_tape U mismatch!"
        assert np.array_equal(sim.q[20:29], init_q[20:29]) and not sim.q[c.free].any()
        sim.run(rev_ops)
        assert np.array_equal(sim.q, init_q) and not sim.sign.any(), f"Combined mid_tape sign error seed={seed}!"
    print(f"  [MID K.Sim] PASS (3 seeds, {len(ix_test):,} legal Ps incl. ALL C==-1 & C==32, 0 signs)", flush=True)

    c_rt = core.Tape(35)
    c_rt.ops = fwd_ops + rev_ops
    c_rt.nbits = c.nbits
    mid_kmx = HERE / "mid_l7_k10.kmx"
    mid_kmx.write_bytes(K.kmx_text(c_rt, list(range(29))).encode("ascii"))
    aud = audit_kmx(mid_kmx)
    assert abs(aud["expected"] - meta["mid_total"]) < 1e-9, (aud, meta["mid_total"])
    print(f"  [MID audit] PASS: expected={aud['expected']:.4f} T, static={aud['static']}, meas={aud['measurements']}", flush=True)

    ops, _, _ = B.parse_kmx(mid_kmx)
    invs = sorted({o.bit for o in ops if o.code == B.C_BINV})
    rows_all = (p7 & ((1 << 20) - 1)) | (((p7 * 617 + 37) & 511) << 20)
    tot_rs = 0
    for vals in itertools.product((0, 1), repeat=len(invs)):
        forced = dict(zip(invs, vals))
        for lo in range(0, len(p7), 131072):
            rep = proof_batch(mid_kmx, rows_all[lo:min(len(p7), lo + 131072)], forced)
            tot_rs += rep["residual_signs"]
    assert tot_rs == 0
    print(f"  [MID proof_batch] PASS! ALL {1<<len(invs)} branches x ALL {len(p7):,} legal Ps -> residual_signs=0 ({time.perf_counter()-t0:.1f}s)", flush=True)
    return aud


def run_post_passes_local(lines):
    """Run ONLY exact algebraic post-passes (simplify + clifford.reduce_circuit) inside HERE!
    NOTE: Do NOT run sampling-based `affine_erase` — it misclassifies rare C==-1 (6 Ps) / C==32 (74 Ps) gates!"""
    from build import simplify
    from clifford import reduce_circuit

    tmp0 = HERE / "_tmp_post_0.kmx"
    tmp0.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    c0 = audit_kmx(tmp0)

    cur = list(lines)
    while True:
        z = simplify(cur)
        if len(z) == len(cur):
            break
        cur = z
    try:
        cur3, cr = reduce_circuit(cur)
    except Exception as ex:
        cur3, cr = cur, {"error": str(ex)}
    while True:
        z = simplify(cur3)
        if len(z) == len(cur3):
            break
        cur3 = z

    tmp1 = HERE / "_tmp_post_1.kmx"
    tmp1.write_bytes(("\n".join(cur3) + "\n").encode("ascii"))
    c1 = audit_kmx(tmp1)
    tmp0.unlink(missing_ok=True)
    tmp1.unlink(missing_ok=True)
    print(f"  [EXACT POST-PASSES] raw={c0['expected']:.4f} T (static={c0['static']}, lines={len(lines)}), "
          f"post={c1['expected']:.4f} T (static={c1['static']}, lines={len(cur3)}), "
          f"delta={c1['expected']-c0['expected']:+.4f} T, clifford={cr}", flush=True)
    if c1["expected"] <= c0["expected"] + 1e-12 and len(cur3) <= len(lines):
        return cur3, c1, dict(applied=True, raw_expected=c0["expected"], post_expected=c1["expected"],
                              raw_lines=len(lines), post_lines=len(cur3), clifford=cr)
    return lines, c0, dict(applied=False, raw_expected=c0["expected"], post_expected=c1["expected"],
                           raw_lines=len(lines), post_lines=len(cur3), clifford=cr)


def stitch_complete(mid_tape, U_wires, mid_meta):
    f_lines, f_meta = load_j61_front_local()
    k10_meta = json.loads((HERE / "k10_backend_meta.json").read_text())
    b_kmx = HERE / "o35_end_K10_ex_nh5_off119.kmx"
    back_lines = b_kmx.read_text().splitlines()[31:]
    phase = float(k10_meta["phase"])

    reg = list(range(29))
    p, v, k, free = f_meta["P"], f_meta["v"], f_meta["k"], f_meta["free"]
    ml = p + v + k + free
    assert len(ml) == 35 and sorted(ml) == list(range(35))

    mid_rev = mid_tape.rev(mid_tape.ops)
    mid_fwd_copy = core.Tape(35)
    mid_fwd_copy.ops = list(mid_tape.ops)
    mid_fwd_copy.nbits = mid_tape.nbits
    fwd_body = K.kmx_text(mid_fwd_copy, reg).splitlines()[30:]
    h = len(fwd_body)

    mid_copy = core.Tape(35)
    mid_copy.ops = list(mid_tape.ops) + mid_rev
    mid_copy.nbits = mid_tape.nbits
    body = K.kmx_text(mid_copy, reg).splitlines()[30:]
    assert body[:h] == fwd_body, "Forward body prefix mismatch!"

    spare = [ml[x] for x in mid_tape.free]
    assert len(spare) == 5
    bmap = [ml[x] for x in U_wires] + spare[:2] + v + k + spare[2:]
    assert sorted(bmap) == list(range(35))

    b1 = meas_width(f_lines)
    b2 = b1 + meas_width(body)
    mid_mapped = remap_lines(body, ml, b1)
    back_mapped = remap_lines(back_lines, bmap, b2)
    cut = f_meta["split_op"] + 23
    raw_lines = f_lines[:cut] + mid_mapped[:h] + back_mapped + mid_mapped[h:] + f_lines[cut:]

    # Test post-passes (simplify + affine_erase + clifford)
    final_lines, aud, post_info = run_post_passes_local(raw_lines)
    txt = "\n".join(final_lines) + "\n"
    kmx_path = HERE / "invsqrt_l7_q35.kmx"
    kmb_path = HERE / "invsqrt_l7_q35.kmb"
    kmx_path.write_bytes(txt.encode("ascii"))
    kmb_bytes = kmb_encode(txt)
    kmb_path.write_bytes(kmb_bytes)

    # Verify KMB header magic, version=2, nqubits=35, exact op count, and deterministic re-encode!
    import struct
    assert kmb_bytes[:16] == bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
    ver, nq_kmb, nbits_kmb, nreg_kmb, nops_kmb = struct.unpack("<4IQ", kmb_bytes[16:40])
    assert ver == 2 and nq_kmb == 35 and nreg_kmb == 1 and nops_kmb == len(final_lines) - 23
    assert kmb_encode(txt) == kmb_bytes
    print(f"  [KMB HEADER & ENCODE] PASS! kmb_size={len(kmb_bytes):,} bytes, ver={ver}, Q={nq_kmb}, bits={nbits_kmb}, ops={nops_kmb:,}", flush=True)

    nq = 1 + max(int(i) for i in re.findall(r"\bq(\d+)\b", txt))
    assert nq == 35 and len(aud["arbitrary_wires"]) <= 4
    # Note: short_parity.objective(margin) (`phase`) ALREADY includes direct_t/4 (0.25 T)!
    direct_t_eq = aud["phases"].get("direct_t", 0) / 4.0
    phase_rot_only = phase - direct_t_eq
    total_T = aud["expected"] + phase_rot_only + direct_t_eq
    score = nq * total_T

    ledger = dict(
        name="invsqrt_l7_q35_K10_ex_nh5_off119",
        qubits=nq,
        ops=len(final_lines) - 23,
        kmx_path=str(kmx_path),
        kmb_path=str(kmb_path),
        kmx_sha256=hashlib.sha256(kmx_path.read_bytes()).hexdigest(),
        kmb_sha256=hashlib.sha256(kmb_bytes).hexdigest(),
        kmb_bytes=len(kmb_bytes),
        stages=dict(
            front_T=f_meta["products"],
            five_T=mid_meta["five_total"],
            five_fwd_T=mid_meta["five_fwd"],
            five_rev_T=mid_meta["five_rev"],
            lift_T=mid_meta["lift_total"],
            lift_fwd_T=mid_meta["lift_fwd"],
            lift_rev_T=mid_meta["lift_rev"],
            mid_T=mid_meta["mid_total"],
            back_T=float(k10_meta["backend_audit"]["expected"]),
            phase_rot_T=phase_rot_only,
            direct_t_eq=direct_t_eq,
            phase_total_T=phase,
        ),
        audit=aud,
        post_passes=post_info,
        total_T=total_T,
        score_Q_x_C=score,
        phys_margin=int(k10_meta["phys_margin"]),
        front_sha256=f_meta["sha256"],
        back_sha256=hashlib.sha256(b_kmx.read_bytes()).hexdigest(),
    )
    (HERE / "stitch_ledger.json").write_text(json.dumps(ledger, indent=2) + "\n")
    print(f"\n=== STITCHED COMPLETE Q35 CIRCUIT: {kmx_path.name} / {kmb_path.name} ===", flush=True)
    print(f"  Front = {f_meta['products']:.4f} T | FIVE = {mid_meta['five_total']:.4f} T | "
          f"LIFT = {mid_meta['lift_total']:.4f} T | Back = {k10_meta['backend_audit']['expected']:.4f} T | "
          f"Post = {aud['expected']:.4f} T", flush=True)
    print(f"  Phase_rot = {phase_rot_only:.6f} T | direct_t/4 = {direct_t_eq:.4f} T | TOTAL = {total_T:.6f} T | Q*C = {score:.2f}!!", flush=True)
    return ledger


def main():
    t0 = time.perf_counter()
    print("=== 1. Building combined P -> U mid_tape (FIVE K10 v4 + LIFT_nocap) ===", flush=True)
    c, U_wires, meta = build_mid_tape()
    print(f"  peak={meta['peak']}, FIVE={meta['five_total']:.4f} T ({meta['five_fwd']:.2f}+{meta['five_rev']:.2f}), "
          f"LIFT={meta['lift_total']:.4f} T ({meta['lift_fwd']:.2f}+{meta['lift_rev']:.2f}), "
          f"MID={meta['mid_total']:.4f} T", flush=True)

    print("\n=== 2. Exhaustively verifying combined mid_tape on ALL 799,352 legal Ps ===", flush=True)
    verify_mid_exhaustive(c, U_wires, meta)

    print("\n=== 3. Stitching complete Q35 KMX + KMB & running post-passes ===", flush=True)
    stitch_complete(c, U_wires, meta)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
