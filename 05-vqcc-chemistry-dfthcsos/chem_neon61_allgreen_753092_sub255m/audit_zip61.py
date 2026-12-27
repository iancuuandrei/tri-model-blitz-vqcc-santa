# SPDX-License-Identifier: Apache-2.0
"""Zero-import independent raw Kickmix v2 ZIP audit for Neon #61.
Does NOT import kmb61, compiler61, dead_bipartite61, or kickmix.
Parses raw Kickmix v2 binary bytes directly from `best.zip` and independently verifies:
  1. Exact archive layout (`submission.npz` + `angle_k_0.kmb .. angle_k_14.kmb`).
  2. Binary v2 framing, register layout (`selection`, `word_0..word_4`), `nq <= 128`, `Z_POW == 0`, `max_id < 699,050`.
  3. Exhaustive bidirectional reachable-state symbolic proof over ALL 1,473 legal addresses
     (FWD `|a>|B_{k-1}(a)> -> |a>|B_k(a)>` AND REV `|a>|B_k(a)> -> |a>|B_{k-1}(a)>`, 0 dirty scratch,
      0 selection mutation, 0 residual HMR phase across ALL independent HMR events).
  4. Optional exact DF-THC chemistry comparison against original read-only Target A `submission.npz`.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import zipfile
import numpy as np

RAW_MAGIC = bytes.fromhex("d750c7d5c329d326e3cc9f6834f2b8bf")
RAW_OP = {17: "X", 33: "CX", 49: "CCX", 80: "HMR", 128: "NEG", 144: "Z", 160: "CZ"}


def parse_raw_kmb_v2(raw: bytes, ns: int = 11, brot: int = 7, J: int = 5):
    mv = memoryview(raw)
    assert len(mv) >= 104, "Truncated KMB header"
    assert bytes(mv[:16]) == RAW_MAGIC, "Invalid Kickmix v2 magic"
    ver, nq, nb, nreg, nop, n3, n2, n1, nbit, ncond, na, nt, nchar = struct.unpack_from("<4I9Q", mv, 16)
    assert ver == 2, f"Unsupported version {ver}"
    assert na == 0, f"Nonzero Z_POW count: na={na}"
    assert nt == 0 and nchar == 0, f"Unexpected nonzero counts: nt={nt}, nchar={nchar}"
    assert nreg == J + 1, f"Expected {J + 1} registers, got {nreg}"
    assert ns + brot * J <= nq <= 128, f"Qubit width {nq} out of bounds!"
    max_id = max(nq, nb) - 1
    assert max_id < 699050, f"max_id={max_id} >= 699050!"

    pos = 104
    def next_pkt(exp_kind: int):
        nonlocal pos
        kind, ln = struct.unpack_from("<QQ", mv, pos)
        assert kind == exp_kind and pos + 16 + ln <= len(mv), f"Bad packet kind={kind} exp={exp_kind}"
        pos += 16 + ln
        return mv[pos - ln : pos]

    exp_regs = [("selection", list(range(ns)))] + [
        (f"word_{j}", list(range(ns + brot * j, ns + brot * (j + 1)))) for j in range(J)
    ]
    for rname, qlist in exp_regs:
        b = next_pkt(0)
        ln, n = struct.unpack_from("<II", b)
        assert bytes(b[8 : 8 + ln]).decode() == rname and n == len(qlist)
        got = list(b[8 + ln :].cast("I"))
        assert got == [q | 0x80000000 for q in qlist], f"Register mismatch for {rname}"

    codes = bytes(next_pkt(1))
    assert len(codes) == nop
    streams = [list(next_pkt(i).cast("I")) for i in range(2, 10)]
    assert [len(s) for s in streams] == [n3, n3, n3, n2, n2, n1, nbit, ncond]
    assert len(next_pkt(10)) == 0
    assert bytes(next_pkt(11)) == bytes(8)
    assert pos == len(mv), "Trailing bytes after KMB end"

    it = [iter(s) for s in streams]
    ops = []
    counts = {k: 0 for k in RAW_OP.values()}
    word_controls = 0
    word_set = set(range(ns, ns + brot * J))
    for c in codes:
        assert c in RAW_OP, f"Illegal opcode {c}"
        name = RAW_OP[c]
        counts[name] += 1
        if name == "CCX":
            c1, c2, t = next(it[0]), next(it[1]), next(it[2])
            assert c1 != c2 and c1 != t and c2 != t and max(c1, c2, t) < nq
            if c1 in word_set: word_controls += 1
            if c2 in word_set: word_controls += 1
            ops.append(("CCX", c1, c2, t))
        elif name == "CX":
            c1, t = next(it[3]), next(it[4])
            assert c1 != t and max(c1, t) < nq
            if c1 in word_set: word_controls += 1
            ops.append(("CX", c1, t))
        elif name == "X":
            t = next(it[5]); assert t < nq
            ops.append(("X", t))
        elif name == "HMR":
            q, b = next(it[5]), next(it[6]); assert q < nq and b < nb
            ops.append(("HMR", q, b))
        elif name == "NEG":
            b = next(it[7]); assert b < nb
            ops.append(("NEG", b))
        elif name == "Z":
            q, b = next(it[5]), next(it[7]); assert q < nq and b < nb
            ops.append(("Z", q, b))
        elif name == "CZ":
            q1, q2, b = next(it[3]), next(it[4]), next(it[7])
            assert q1 != q2 and max(q1, q2) < nq and b < nb
            ops.append(("CZ", q1, q2, b))
    assert all(next(x, None) is None for x in it)
    return nq, nb, max_id, ops, counts, word_controls


def simulate_independent(nq: int, nb: int, ops: list[tuple], A: int, ns: int, brot: int, J: int, init_words: np.ndarray, exp_words: np.ndarray):
    all_ones = (1 << A) - 1
    st = [0] * nq
    for b in range(ns):
        v = 0
        for a in range(A):
            if (a >> b) & 1:
                v |= 1 << a
        st[b] = v
    init_sel = st[:ns].copy()
    for j in range(J):
        for b in range(brot):
            v = 0
            for a in range(A):
                if (int(init_words[a, j]) >> b) & 1:
                    v |= 1 << a
            st[ns + brot * j + b] = v

    phase = {}
    for op in ops:
        name = op[0]
        if name == "X":
            st[op[1]] ^= all_ones
        elif name == "CX":
            st[op[2]] ^= st[op[1]]
        elif name == "CCX":
            st[op[3]] ^= st[op[1]] & st[op[2]]
        elif name == "HMR":
            q, c = op[1], op[2]
            assert c not in phase, f"Duplicate classical bit {c}"
            phase[c] = st[q]
            st[q] = 0
        elif name == "NEG":
            phase[op[1]] ^= all_ones
        elif name == "Z":
            phase[op[2]] ^= st[op[1]]
        elif name == "CZ":
            phase[op[3]] ^= st[op[1]] & st[op[2]]

    sel_err = sum((st[b] ^ init_sel[b]).bit_count() for b in range(ns))
    scr_err = sum(st[q].bit_count() for q in range(ns + brot * J, nq))
    phase_err = sum(p.bit_count() for p in phase.values())
    word_err = 0
    for j in range(J):
        for b in range(brot):
            exp_v = 0
            for a in range(A):
                if (int(exp_words[a, j]) >> b) & 1:
                    exp_v |= 1 << a
            word_err += (st[ns + brot * j + b] ^ exp_v).bit_count()
    return sel_err, scr_err, phase_err, word_err


def audit_best_zip(zip_path: Path, orig_npz_path: Path | None = None, out_json: Path | None = None):
    zip_bytes = zip_path.read_bytes()
    zip_sha = hashlib.sha256(zip_bytes).hexdigest()
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = sorted(zf.namelist())
        exp_names = sorted(["submission.npz"] + [f"angle_k_{k}.kmb" for k in range(15)])
        assert names == exp_names, f"Unexpected ZIP entries: {names}"
        sub_bytes = zf.read("submission.npz")
        sub_sha = hashlib.sha256(sub_bytes).hexdigest()
        sub = np.load(io.BytesIO(sub_bytes), allow_pickle=False)
        aw = np.asarray(sub["angle_words"], dtype=np.int64)
        edges = np.asarray(sub["tree_edges"], dtype=np.int64)
        brot = int(sub["brot"])
        assert aw.shape == (1473, 75) and brot == 7 and edges.shape == (75, 2)
        A = aw.shape[0]
        ns, J = 11, 5

        per_loader = []
        total_ccx = 0
        total_hmr = 0
        total_gates = 0
        total_wc = 0
        max_nq = 0
        max_id_all = 0

        for k in range(15):
            raw = zf.read(f"angle_k_{k}.kmb")
            sha = hashlib.sha256(raw).hexdigest()
            nq, nb, max_id, ops, counts, wc = parse_raw_kmb_v2(raw, ns, brot, J)
            prev_J = np.zeros((A, J), dtype=np.int64) if k == 0 else aw[:, (k - 1) * J : k * J]
            next_J = aw[:, k * J : (k + 1) * J]
            f_sel, f_scr, f_ph, f_w = simulate_independent(nq, nb, ops, A, ns, brot, J, prev_J, next_J)
            r_sel, r_scr, r_ph, r_w = simulate_independent(nq, nb, ops, A, ns, brot, J, next_J, prev_J)
            assert (f_sel, f_scr, f_ph, f_w) == (0, 0, 0, 0), f"FWD failed on k={k}: {(f_sel, f_scr, f_ph, f_w)}"
            assert (r_sel, r_scr, r_ph, r_w) == (0, 0, 0, 0), f"REV failed on k={k}: {(r_sel, r_scr, r_ph, r_w)}"
            total_ccx += counts["CCX"]
            total_hmr += counts["HMR"]
            total_gates += len(ops)
            total_wc += wc
            max_nq = max(max_nq, nq)
            max_id_all = max(max_id_all, max_id)
            per_loader.append({
                "k": k,
                "sha256": sha,
                "bytes": len(raw),
                "nq": nq,
                "nb": nb,
                "max_id": max_id,
                "ccx": counts["CCX"],
                "hmr": counts["HMR"],
                "n_gates": len(ops),
                "word_controls": wc,
                "z_pow": 0,
                "fwd_exact_1473": True,
                "rev_exact_1473": True,
            })

    chem_check = None
    if orig_npz_path is not None and orig_npz_path.exists():
        sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
        from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower
        from dfthcsos.scoreinfra.reference import load_factorization, load_reference, check_fcidump, load_fixed_shifts, UPPER_ENERGY
        from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

        z_orig_raw = np.load(orig_npz_path, allow_pickle=False)
        p_orig = load_factorization(orig_npz_path); p_orig.update(load_fixed_shifts())
        ref = load_reference(check_fcidump())
        S_mat = np.asarray(symmetric_from_lower(p_orig["Hsym_lower"], 76), dtype=np.float64)
        beta_1 = float(p_orig["H1_I"]) - 0.5 * float(np.trace(S_mat))

        w_o = np.asarray(p_orig["W"], dtype=np.float64)
        Wo_o = np.asarray(p_orig["H2_I"], dtype=np.float64) - np.sum(w_o, axis=1)
        m_o = evaluate_dfthc_angle_words(np.asarray(z_orig_raw["angle_words"], dtype=np.int64), w_o, Wo_o, S_mat, beta_1, ref, brot=7, tree_edges=np.asarray(z_orig_raw["tree_edges"], dtype=np.int64), energy_upper=UPPER_ENERGY)

        w_n = np.asarray(sub["W"], dtype=np.float64)
        Wo_n = np.asarray(sub["H2_I"], dtype=np.float64) - np.sum(w_n, axis=1)
        m_n = evaluate_dfthc_angle_words(aw, w_n, Wo_n, S_mat, beta_1, ref, brot=7, tree_edges=edges, energy_upper=UPPER_ENERGY)

        diffs = {}
        for key in ["error_1", "error_2", "Lambda", "E_SOS", "E_gap", "lambda_eff"]:
            d = abs(float(m_n[key]) - float(m_o[key]))
            assert d < 1e-12, f"Chemistry drift on {key}: {d}"
            diffs[key] = d

        from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
        sf = SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=10, beta=7)
        t_non = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
        q_out = sf.outer_state_prep_qubit_cost()
        q_in = sf.inner_state_prep_qubit_cost()
        q_pers = q_out["persistent"] + q_in["persistent"]
        q_temp = max(q_out["temporary"], q_in["temporary"])
        Q_tot = q_pers + 5 * 7 + max(q_temp, max_nq - 11 - 5 * 7)
        T_walk = t_non + 2 * int(total_ccx)
        exact_score = float(m_n["lambda_eff"]) * Q_tot * T_walk
        chem_check = {
            "max_diffs": diffs,
            "error_1_mHa": float(m_n["error_1"]) * 1000.0,
            "error_2_mHa": float(m_n["error_2"]) * 1000.0,
            "lambda_eff": float(m_n["lambda_eff"]),
            "Q": int(Q_tot),
            "T_nonloader": int(t_non),
            "T_walk": int(T_walk),
            "exact_score": exact_score,
        }

    report = {
        "zip_path": str(zip_path),
        "zip_sha256": zip_sha,
        "submission_npz_sha256": sub_sha,
        "loaders_checked": 15,
        "transitions_verified_exact": 15 * 1473 * 2,
        "max_qubits": max_nq,
        "max_id": max_id_all,
        "total_z_pow": 0,
        "total_ccx": total_ccx,
        "total_hmr": total_hmr,
        "total_gates": total_gates,
        "total_word_controls": total_wc,
        "all_fwd_rev_zero_error": True,
        "chemistry": chem_check,
        "per_loader": per_loader,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    print(f"[INDEPENDENT RAW ZIP AUDIT PASS] {zip_path.name}: 15/15 loaders, 44,190/44,190 FWD+REV exact, "
          f"CCX={total_ccx}, max_nq={max_nq}<=128, Z_POW=0, max_id={max_id_all}<699050")
    if chem_check:
        print(f"  Chemistry: e1={chem_check['error_1_mHa']:.4f} mHa, e2={chem_check['error_2_mHa']:.4f} mHa, "
              f"Q={chem_check['Q']}, T_walk={chem_check['T_walk']}, Score={chem_check['exact_score']:,.0f} ({chem_check['exact_score']/1e6:.2f}M)")
    return report


if __name__ == "__main__":
    WS = Path(__file__).resolve().parent
    zp = Path(sys.argv[1]) if len(sys.argv) > 1 else (WS / "release" / "best.zip")
    orig = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz")
    outj = Path(sys.argv[3]) if len(sys.argv) > 3 else (WS / "verify_logs" / "independent_zip_audit.json")
    audit_best_zip(zp, orig, outj)
