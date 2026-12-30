# SPDX-License-Identifier: Apache-2.0
"""Unified Q35 (m=6, F1=5, F2=1) outer circuit builder & verifier:
  - Frontend: NORM(U5) + ROOT + CENTRE + o35_div1(S5b, retire=True) + o35_div2(div2_scale_clean)
              => 769.75 T (peak 35, 6 clean wires after P, v, min(k,7))
  - Backend:  o35_end(high_t=False)
              => 500.50 T (peak 35, MAIN 365.50 + END 135.00)
  - Total verified outer arithmetic = 1,270.25 T + 240.812040 T phase = 1,511.062040 T (52,887.17 pts)
  - Remaining P -> U budget strictly below 58,000 = 146.080817 T!
"""
import os, sys, json, re, hashlib, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
C58 = ARCH / "council58"
SKIP = C58 / "skip"
sys.path[:0] = [
    str(C58),
    str(C58 / "engine"),
    str(C58 / "engine" / "vendor"),
    str(ARCH / "neon58_short"),
    str(ARCH / "o35_div1"),
    str(ARCH / "o35_div2"),
    str(ARCH / "o35_end"),
]

import core
from core import K
from audit_cost import count as audit_kmx
from binary import encode as kmb_encode
from short_norm import norm_fwd_q35, norm_rev_q35
from short_audit import SPECS, front as front_db, N, batches, offset
import full_domain_verify as FD
import div1_opt
import div2_scale_opt
import o35_end

TOK = re.compile(r"\b([qb])(\d+)\b")


def remap_lines(lines, wire, base):
    assert sorted(wire) == list(range(35))
    def edit(m):
        tag, i = m.groups()
        return tag + str(wire[int(i)] if tag == "q" else base + int(i))
    return [TOK.sub(edit, l) for l in lines]


def meas_width(lines):
    return max([-1] + [int(i) for l in lines for i in re.findall(r"\bb(\d+)\b", l)]) + 1


def build_front_opt(use_u5=True):
    """Build combined Q35 m=6 frontend: NORM(U5)+ROOT+CENTRE+o35_div1(S5b)+o35_div2(clean)."""
    c = core.Tape(35)
    x = list(range(22))
    small = SPECS[0]["small_n"]
    c.tag("NORM")
    blk = c.begin_block()
    flags = norm_fwd_q35(c, x, small)
    c.end_block(blk)
    ops, pool, live = c.ops, c.free[:], c.live
    c.ops = []
    norm_rev_q35(c, x, flags, small, use_u5)
    c.blocks[blk] = c.ops
    c.ops, c.free, c.live = ops, pool, live
    assert flags == [22, 23, 25, 29]
    c.reclaim([24])
    c.swap(24, 25)
    c.swap(25, 29)
    c.free_([29])
    c.tag("ROOT")
    core.root.st_root(c, x, 6)
    c.tag("CENTRE")
    target = x[6:16]
    qs = x[16:22]
    cw = qs[0]
    cp = c.alloc()[0]
    c.cx(cw, cp)
    core.A.frame(c, cw, target)
    c.flip(qs)
    core.plus(c, [core.ONE, cp] + qs + [core.ONE], target)
    c.flip(qs)
    core.A.frame(c, cw, target)
    c.cx(cw, cp)
    c.free_([cp])
    c.flip(qs)
    c, d, left = div1_opt.build(c, retire=True, strategy="S5b")
    assert left == [], f"Expected empty left from div1_opt, got {left}"
    v = list(range(16, 22))
    k = list(range(22, 26))
    p, flags_out = div2_scale_opt.div2_scale_clean(c, d, v, k)
    assert len(c.free) == 6 and set(c.free).isdisjoint(p + v + flags_out)
    assert c.peak == 35
    return c, p, v, flags_out


def build_back_opt(cfg=None, high_t=False):
    if cfg is None:
        cfg = json.loads((C58 / "body_select0.json").read_text())
    c, doc = o35_end.make(cfg, high_t=high_t)
    assert c.peak == 35
    return c, doc


def make_front_lines(use_u5=True):
    c, p, v, k = build_front_opt(use_u5=use_u5)
    fwd_lines = K.kmx_text(c, list(range(22))).splitlines()
    split = len(fwd_lines)
    rev = c.rev(c.ops)
    cost = c.toffolis_exp() + c.toffolis_exp(rev)
    stages = c.summary()
    c.ops.extend(rev)
    full_lines = K.kmx_text(c, list(range(22))).splitlines()
    assert full_lines[:split] == fwd_lines
    meta = dict(
        split_op=split - 23,
        P=p, v=v, k=k, free=list(c.free),
        peak=c.peak, products=cost,
        stages=stages,
    )
    return full_lines, meta


def make_back_lines(cfg=None, high_t=False):
    c, doc = build_back_opt(cfg=cfg, high_t=high_t)
    # Backend inputs: U(0..20), v(23..28), k(29..31) -> 30 inputs + 1 header = 31 lines
    lines = K.kmx_text(c, list(range(21)) + list(range(23, 32))).splitlines()
    return lines[31:], doc


def load_j61_front():
    """Load pre-verified 761.75 T j6_1 frontend from architecture/o35_curve/."""
    curve_dir = ARCH / "o35_curve"
    f_kmx = curve_dir / "j61_front_opt.kmx"
    res = json.loads((curve_dir / "results.json").read_text())
    f_info = res["front"] if "front" in res else res["j61_front_opt"]
    f_lines = f_kmx.read_text().splitlines()
    f_meta = dict(
        split_op=f_info["split_op"],
        P=f_info["P"],
        v=f_info["v"],
        k=f_info["k"],
        free=f_info["free"],
        products=f_info.get("expected", f_info.get("products", 761.75)),
    )
    return f_lines, f_meta


def stitch_j61(curve_name, mid_tape, U_wires, run_name, out_dir=None, custom_back_lines=None):
    """Stitch j61_front_opt.kmx (761.75 T) + mid_tape + o35_end_<curve_name>.kmx (500.50 T) -> full Q35 KMX + KMB."""
    curve_dir = ARCH / "o35_curve"
    masks = json.loads((curve_dir / "j61_backend_masks.json").read_text())
    entry = masks[curve_name]
    f_tuple = load_j61_front()
    if custom_back_lines is None:
        b_kmx = Path(entry["backend_kmx"])
        b_lines = b_kmx.read_text().splitlines()[31:]
    else:
        b_lines = custom_back_lines
    phase = entry["bridge_verification"]["phase"] if "phase" in entry.get("bridge_verification", {}) else entry["cfg"]["phase_fit"]["phase"]
    return stitch_full(f_tuple, mid_tape, U_wires, b_lines, run_name, phase=phase, out_dir=out_dir)


def stitch_full(front_tuple, mid_tape, U_wires, back_lines, name, phase=240.81203984901856, out_dir=None):
    """Stitch front + mid + back into a complete Q35 KMX + KMB with exact audit."""
    f_lines, f_meta = front_tuple
    reg = list(range(29))
    p, v, k, free = f_meta["P"], f_meta["v"], f_meta["k"], f_meta["free"]
    ml = p + v + k + free
    assert len(ml) == 35 and sorted(ml) == list(range(35))
    h = len(K.kmx_text(mid_tape, reg).splitlines()) - 30
    mid_rev = mid_tape.rev(mid_tape.ops)
    mid_cost = mid_tape.toffolis_exp() + mid_tape.toffolis_exp(mid_rev)
    mid_copy = core.Tape(35)
    mid_copy.ops = mid_tape.ops + mid_rev
    body = K.kmx_text(mid_copy, reg).splitlines()[30:]
    spare = [ml[x] for x in mid_tape.free]
    assert len(spare) == 5, f"Expected 5 free wires after mid, got {len(spare)}"
    bmap = [ml[x] for x in U_wires] + spare[:2] + v + k + spare[2:]
    assert sorted(bmap) == list(range(35))
    b1 = meas_width(f_lines)
    b2 = b1 + meas_width(body)
    mid_mapped = remap_lines(body, ml, b1)
    back_mapped = remap_lines(back_lines, bmap, b2)
    cut = f_meta["split_op"] + 23
    out_lines = f_lines[:cut] + mid_mapped[:h] + back_mapped + mid_mapped[h:] + f_lines[cut:]
    txt = "\n".join(out_lines) + "\n"
    folder = Path(out_dir) if out_dir else (HERE / name)
    folder.mkdir(parents=True, exist_ok=True)
    kmx = folder / "invsqrt.kmx"
    kmb = folder / "invsqrt.kmb"
    kmx.write_bytes(txt.encode("ascii"))
    kmb.write_bytes(kmb_encode(txt))
    audit = audit_kmx(kmx)
    nq = 1 + max(int(i) for i in re.findall(r"\bq(\d+)\b", txt))
    assert nq == 35 and len(audit["arbitrary_wires"]) <= 4
    expected_score = (audit["expected"] + phase) * nq
    doc = dict(
        name=name, qubits=nq, ops=len(out_lines) - 23,
        sha256_kmb=hashlib.sha256(kmb.read_bytes()).hexdigest(),
        sha256_kmx=hashlib.sha256(kmx.read_bytes()).hexdigest(),
        front_T=f_meta["products"], mid_T=mid_cost,
        audit=audit, phase=phase, expected_score=expected_score,
        cut=dict(front_ops=cut - 23, mid_ops=h, back_ops=len(back_lines)),
    )
    (folder / "ledger.json").write_text(json.dumps(doc, indent=2) + "\n")
    return doc


def test_post_passes(kmx_lines, label):
    """Test if council58/skip simplify + affine_erase + clifford finds ANY extra savings."""
    sys.path.insert(0, str(SKIP))
    from build import simplify
    from affine_erase import find as ae_find, rewrite as ae_rewrite
    from clifford import reduce_circuit
    lines = list(kmx_lines)
    while True:
        z = simplify(lines)
        if len(z) == len(lines):
            break
        lines = z
    tmp0 = HERE / f"_tmp_{label}_0.kmx"
    tmp0.write_text("\n".join(lines) + "\n")
    c0 = audit_kmx(tmp0)
    hits = ae_find(lines)
    if hits:
        lines2 = ae_rewrite(lines, hits)
    else:
        lines2 = lines
    try:
        lines3, cr = reduce_circuit(lines2)
    except Exception as ex:
        lines3, cr = lines2, {"error": str(ex)}
    tmp1 = HERE / f"_tmp_{label}_1.kmx"
    tmp1.write_text("\n".join(lines3) + "\n")
    c1 = audit_kmx(tmp1)
    tmp0.unlink(missing_ok=True)
    tmp1.unlink(missing_ok=True)
    print(f"  [{label}] raw={c0['expected']:.4f} T (static={c0['static']}), "
          f"affine_erase hits={len(hits)}, post={c1['expected']:.4f} T (static={c1['static']}), "
          f"delta={c1['expected'] - c0['expected']:+.4f} T, clifford={cr}")
    return c0, c1, hits


def main():
    t0 = time.perf_counter()
    print("=== 1. Building & auditing combined Q35 outer blocks ===")
    f_lines, f_meta = make_front_lines(use_u5=True)
    b_lines_body, b_doc = make_back_lines(high_t=False)
    f_path = HERE / "outer_front_769_75.kmx"
    f_path.write_text("\n".join(f_lines) + "\n")
    f_aud = audit_kmx(f_path)
    print(f"  FRONT: expected={f_aud['expected']:.4f} T (static={f_aud['static']}, meas={f_aud['measurements']}, peak={f_meta['peak']})")
    for row in f_meta["stages"]:
        print(f"    {row[0]:10s}: peak={row[2]:2d}  fwd={row[3]:7.3f}  rev={row[4]:7.3f}  tot={row[3]+row[4]:7.3f}")

    c_back, _ = build_back_opt(high_t=False)
    b_full = K.kmx_text(c_back, list(range(21)) + list(range(23, 32))).splitlines()
    b_path = HERE / "outer_back_500_50.kmx"
    b_path.write_text("\n".join(b_full) + "\n")
    b_aud = audit_kmx(b_path)
    print(f"  BACK:  expected={b_aud['expected']:.4f} T (static={b_aud['static']}, meas={b_aud['measurements']}, peak={c_back.peak})")

    phase = 240.81203984901856
    outer_tot = f_aud["expected"] + b_aud["expected"] + phase
    bud_58k = 58000.0 / 35.0 - outer_tot
    print(f"\n  OUTER TOTAL = {f_aud['expected']:.4f} + {b_aud['expected']:.4f} + {phase:.6f} = {outer_tot:.6f} T ({outer_tot*35:.2f} pts)")
    print(f"  STRICT REMAINING P->U BUDGET (< 58,000) = {bud_58k:.6f} T")

    print("\n=== 2. Quick K.Sim verification of combined front (first 4096 + random 4096) ===")
    c_f, p, v, k = build_front_opt(use_u5=True)
    rev_f = c_f.rev(c_f.ops)
    db = front_db(0)
    rng = np.random.default_rng(2026)
    xs = np.unique(np.r_[np.arange(1, 4097, dtype=np.int64), rng.integers(1, N + 1, 4096, dtype=np.int64)])
    for seed in (11, 22, 33):
        s = K.Sim(len(xs), 35, seed=seed)
        s.set_word(range(22), xs)
        init_q = s.q.copy()
        s.run(c_f.ops)
        assert np.array_equal(s.get_word(p, True), db["p"][xs - 1])
        assert np.array_equal(s.get_word(v), db["q"][xs - 1] - 64)
        assert np.array_equal(s.get_word(k), np.minimum(7, db["k"][xs - 1]))
        assert not s.q[c_f.free].any()
        s.run(rev_f)
        assert np.array_equal(s.q, init_q)
        actual = s.ang + (s.sign.astype(np.uint64) << 63)
        expect = (offset(xs) + (((16 <= xs) & (xs <= 63)) | (xs <= 7)).astype(np.int64)).astype(np.uint64) << 61
        assert np.array_equal(actual, expect), "Phase mismatch in combined front!"
    print(f"  FRONT K.Sim PASS on {len(xs)} inputs x 3 seeds! ({time.perf_counter()-t0:.1f}s)")

    print("\n=== 3. Checking post-pass affine_erase + clifford on FRONT and BACK ===")
    test_post_passes(f_lines, "front")
    test_post_passes(b_full, "back")


if __name__ == "__main__":
    main()
