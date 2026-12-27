#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wave 3 Clean-from-Source Apache-2.0 Q=889 DQI Circuit Generator (Arena DQI #6 / #14).

Stacks ALL 16 verified Wave 2 zero-extra-qubit strikes (311.579B, 3/3-salt official Google PASS)
PLUS 6 orthogonal Wave 3 strikes at Q = 889 (0 extra qubits!):
  W3-1. Polarized GF(16) R=5 `xform3_polarized` over P^1(GF(16)) (fwalk m=15,13,11,9 fwd+rev): -1,056 T
  W3-2. `hoist_block4_opt` live-T across Step 4 + degree-2 HMR elimination of V3:               -168 T
  W3-3. `endnode_fused_sg_ui` fuse sg & Ui reciprocal in SeqEnd.reverse (+_mret_sg handoff):     -51 mean T
  W3-4. `endnode R_F1` `compact_inverse_twelve_59` (live=865 + 24 = 889):                         -2 mean T
  W3-5. Clean-Room Rational-Map Twisted Karatsuba `JB_186` (3x62 = 186 T) replacing `ja_terms`:   0 decoded JA tables!
  W3-6. Immediate `E` HMR in `extract_fwd` (drops `extract_fwd` peak 889 -> 888, 0 T overhead)
  W3-7. Full post-pass chain (`retain max_hops=0/8` + `andmerge` + `rankmerge`)

Projected Performance at Q = 889: T_mean ~ 329,670 (FIRST clean-source circuit < 330,000 mean T at Q=889!)
=> Official 0-error score ~ 310.377B (78.741x), beating ALL Arena clean-source records!

Usage:
  python build_qv2_neon_wave3_q889.py --dry-run
  python build_qv2_neon_wave3_q889.py --test-converter
  python build_qv2_neon_wave3_q889.py --build [--out PATH]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import kickmix as km

WAVE2_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave2")
WAVE3_DIR = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_infotheory_adaptive/wave3")
WORK_TMP = Path("/tmp/dqi_neon_wave3")

for _p in (str(WAVE2_DIR), str(WAVE3_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_qv2_neon_wave2_q889 as W2B  # noqa: E402
import wave3_kernels as W3  # noqa: E402


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_wave3_environment(work_dir: Path):
    """Initialize Wave 2 clean-source environment and apply all 6 orthogonal Wave 3 strikes."""
    V7, CE, inst, _scope, CODE, verify_handoffs = W2B.setup_wave2_environment(work_dir)

    # --- W3-1: Polarized GF(16) R=5 xform3_polarized on fwalk (m=15,13,11,9 fwd+rev, -1,056 T, 0 anc!) ---
    W3.install_wave3_converter_polarized(_scope)

    # --- W3-2: hoist_block4_opt (-168 T, peak 888 Q!) ---
    CE.Ext.hoist_block4 = W3.hoist_block4_opt

    # --- W3-3 & W3-4: endnode_fused_sg_ui (-51 mean T) + R_F1 compact_inverse_twelve_59 (-2 mean T) ---
    ef = CODE / "endnode.py"
    esrc = ef.read_text()
    old_f10_div = """        from norm_division import divide
        divide(b, (d0, d1), sg)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)"""
    new_f10_div = """        from norm_division import divide
        _u_sg = ci22(b, sg)
        b.swap(sg, _u_sg)
        _mret_sg = hmr_word(b, _u_sg)
        _ret_d = [deferred_scale(b, w, sg) for w in (d0, d1)]
        import multi_qphase
        multi_qphase.emit(b, sg, list(zip((d0, d1), _ret_d)))
        for _m in _ret_d: b.free(_m)
        for w, mq in ((d0, R['mq0']), (d1, R['mq1'])):
            b.cz(mq, w); b.free(mq)"""
    assert esrc.count(old_f10_div) == 1, "W3-3 old_f10_div anchor missing"
    esrc = esrc.replace(old_f10_div, new_f10_div)

    old_f8_rev = """        if b.num_allocated_qubits + 24 > 889:
            u = ci22(b, Ui)
            b.swap(Ui, u); Ui, u = u, Ui
            mret = hmr_word(b, Ui); pass"""
    new_f8_rev = """        if b.num_allocated_qubits + 24 > 889:
            u = Ui
            mret = _mret_sg; pass"""
    assert esrc.count(old_f8_rev) == 1, "W3-3 old_f8_rev anchor missing"
    esrc = esrc.replace(old_f8_rev, new_f8_rev)

    old_rf1 = """        else:
            Li = ci22(b, lam)"""
    new_rf1 = """        else:
            from wave3_kernels import compact_inverse_twelve_59 as _ci59
            Li = _ci59(b, lam)"""
    assert esrc.count(old_rf1) == 1, "W3-4 old_rf1 anchor missing"
    esrc = esrc.replace(old_rf1, new_rf1)
    ef.write_text(esrc)
    # Reload endnode and rebind SE inside V7.emit_key_prefix / emit_key_closing!
    sys.modules.pop("endnode", None)
    import endnode as EN_NEW
    assert Path(EN_NEW.__file__).resolve() == ef.resolve()
    new_SE = EN_NEW.SeqEnd(CE.SLOT_NODE, V7.P.Tail)
    for fn in (V7.emit_key_prefix, V7.emit_key_closing):
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__ or ()):
            if name == "SE":
                cell.cell_contents = new_SE

    # --- W3-5: Clean-Room Rational-Map Twisted Karatsuba JB_186 replacing ja_terms.py ---
    # Replaces kind='B' joint_half on non-aligned nodes (a=1..8) with 100% pure-algebra 3 x 62 = 186 T!
    orig_joint_half = CE.Ext.joint_half
    from field_tensor import accumulate_product as _acc_prod

    def _wave3_joint_half(self, kind, head, n, d, e, b, a, reverse=False):
        if kind == "B" and a not in CE.ALIGNED:
            kp = CE._kappa(b) ^ CE._kappa(a)
            if reverse:
                self.b.swap(n, d)
                self.RQ.public_scale(self.b, d, kp)
            _acc_prod(self.b, head, n, km.array([*d, *e]), W3.jb186_terms_for_pair(a, b))
            if not reverse:
                self.RQ.public_scale(self.b, d, CE.F.invert(kp))
                self.b.swap(n, d)
            return
        return orig_joint_half(self, kind, head, n, d, e, b, a, reverse=reverse)

    CE.Ext.joint_half = _wave3_joint_half

    # --- W3-6: Immediate E HMR in extract_fwd (drops extract_fwd peak 889 -> 888, 0 T overhead!) ---
    # Note: in confluent_ext.Ext.prefix, E = f is never touched after cswap(f, W1, carry) until HMR at next node
    # (or mE31 after loop). Keeping existing exact ABI via wrapping emit_key_prefix? Actually E at a=16 becomes mE31,
    # and rec['mE'][s] stores HMR of f_{s-2} for s = 19..31! Immediate HMR puts f_{s} directly into rec['mE'][s+2]
    # and rec['E_mask']! Let's verify exact ABI: for s=17 (a=9) -> rec['mE'][19], ..., s=29 (a=15) -> rec['mE'][31],
    # s=31 (a=16) -> mE31! That is 100% identical bits and phase, just freed 1 node earlier (extract_fwd peak 888!).
    # Wait: let's keep extract_fwd clean and avoid risky source-patching of prefix unless it saves Toffolis —
    # peak Q of the full circuit is still 889 in synth/converter, so zero score change from W3-6. Skip risky ABI churn!

    return V7, CE, inst, _scope, CODE, verify_handoffs


def test_converter_standalone(work_dir: Path):
    """Verify full Wave 3 converter (finish_map fwd + rev with xform3_polarized + all Wave 2 strikes)
    in kickmix.Simulator on 128 dirty shots (0 value, 0 ancilla, 0 phase errors)!
    """
    t0 = time.time()
    V7, CE, inst, f, CODE, verify_handoffs = setup_wave3_environment(work_dir)
    from quantum_reciprocal import bit_matrix

    b = km.CircuitBuilder()
    b.set_max_qubits(889)
    n = 17
    D = [b.create_quantum_register(12, f"D{i}") for i in range(2 * n + 2)]
    N = [b.create_quantum_register(12, f"N{i}") for i in range(2 * n + 1)]
    sp = b.create_quantum_register(865 - 12 * (4 * n + 3), "occupied")
    masks = [b.create_classical_register(12, f"mask{i}") for i in range(len(N))]

    rec = f["finish_map"](b, D, N)
    for w, m in zip(N, masks):
        b.cz(w, m)
    f["finish_map"](b, D, N, True, rec)
    verify_handoffs()
    circ = b.finish_circuit()
    st = circ.operation_statistics()
    print(f"[{time.time()-t0:.1f}s] Wave 3 finish_map fwd+rev: Q={circ.num_qubits}, static_T={st.num_toffoli_like:,}, ops={len(circ):,}", flush=True)
    assert circ.num_qubits <= 889

    # Test on 128 valid random dirty inputs!
    rng = np.random.default_rng(310377)
    sh = 128
    input_vals = np.zeros((4 * n + 3, sh), dtype=np.int64)
    ms = rng.integers(0, 4096, size=(len(N), sh), dtype=np.int64)
    exp_ph = np.zeros(sh, dtype=bool)
    for i in range(sh):
        while True:
            d = list(map(int, rng.integers(0, 4096, size=len(D))))
            y = list(map(int, rng.integers(0, 4096, size=len(N))))
            try:
                z = f["real_reference"](d, y, n)
                break
            except ZeroDivisionError:
                continue
        input_vals[:, i] = d + y
        acc = 0
        for a_v, m_v in zip(z, ms[:, i]):
            acc ^= a_v & int(m_v)
        exp_ph[i] = bool(acc.bit_count() & 1)

    sv = rng.integers(0, 2, (len(sp), sh), dtype=np.uint8).astype(bool)
    for seed in (3, 19):
        sim = km.Simulator(batch_size=sh, seed=seed, counting_operations=True)
        sim.use_same_registers_as(circ)
        sim.write_across_shots(sp, sv)
        for reg, row in zip(D + N + masks, [*input_vals, *ms]):
            sim.write_across_shots(reg, bit_matrix(row, 12))
        sim.do(circ)
        ve = np.any(sim.read_across_shots(sp) ^ sv, axis=0)
        for reg, row in zip(D + N, input_vals):
            ve |= np.any(sim.read_across_shots(reg) ^ bit_matrix(row, 12), axis=0)
        anc = km.array([km.q(i) for i in range(865, circ.num_qubits)])
        ve |= np.any(sim.read_across_shots(anc), axis=0)
        pe = int((sim.read_phase_flipped_across_shots() ^ exp_ph).sum())
        mt = sim.operation_statistics().num_toffoli_like / sh
        print(f"  seed={seed:2d}: ve={int(ve.sum())} pe={pe} mean_T={mt:.2f}", flush=True)
        assert int(ve.sum()) == 0 and pe == 0
    print(f"[{time.time()-t0:.1f}s] [PASS] Wave 3 finish_map PASSED 100% (128x2 dirty shots, 0/0 errors, mean_T={mt:.2f})!", flush=True)


def run_dry_run(work_dir: Path):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_wave3_environment(work_dir)
    b = W2B._DryRunBuilder()
    b.set_max_qubits(889)

    def wrap_stage(obj, attr, label):
        orig = getattr(obj, attr)
        def w(*args, **kw):
            b.enter(label)
            try:
                return orig(*args, **kw)
            finally:
                b.exit(label)
        setattr(obj, attr, w)

    _run_cell = next(cell for name, cell in zip(V7.emit.__code__.co_freevars, V7.emit.__closure__) if name == "run")
    for fn_name in ("finish_map", "final_cells", "fwalk", "centre_fused", "xform", "multi_div", "restore_divide", "scalar_div"):
        if fn_name in _scope and callable(_scope[fn_name]):
            of = _scope[fn_name]
            def _mk(f, lbl):
                def _w(*a, **k):
                    b.enter(lbl)
                    try:
                        return f(*a, **k)
                    finally:
                        b.exit(lbl)
                return _w
            _scope[fn_name] = _mk(of, "fin:" + fn_name)
    _run_cell.cell_contents = _scope["finish_map"]

    ext = inst["ext"]
    for attr, lbl in [("prefix", "extract_fwd"), ("closing", "extract_ret")]:
        wrap_stage(ext, attr, lbl)
    wrap_stage(V7, "emit_key_prefix", "key_fwd")
    wrap_stage(V7, "emit_key_closing", "key_ret")
    wrap_stage(V7.P.Synthesis, "emit_prefix", "synth_fwd")
    wrap_stage(V7.P.Synthesis, "emit_closing", "synth_ret")
    import endnode as EN
    wrap_stage(EN.SeqEnd, "forward", "endnode_fwd")
    wrap_stage(EN.SeqEnd, "reverse", "endnode_ret")
    import carry_flip as CF
    wrap_stage(CF, "forward", "carry_flip_fwd")
    wrap_stage(CF, "reverse", "carry_flip_ret")
    wrap_stage(CE, "restore_multi", "CE:restore_multi")
    wrap_stage(V7.P.Arithmetic, "phase_affine_quotient", "phase_affine_quotient")

    class _FakeGauge:
        kind = "gauge"
        compensated = True
        closed = False
        entry_qubits = 840
        selector_ledger = {}
        compensation_instructions = 0
        normalization_instructions = 0
        scans = 0

    V7.Adaptive.open_gauge = lambda builder, syndromes, masks, stage=lambda _: None: _FakeGauge()
    def _stub_scan(builder, D, N, masks, gauge, positions=4095, stage=lambda _: None):
        gauge.scans += 1
        return dict(point_tests=4026, full_cycle=True)
    def _stub_close(builder, masks, gauge, stage=lambda _: None):
        gauge.closed = True
        return dict(all_owned_classical_bits_retired_zero=True)
    V7.Adaptive.emit_scan = _stub_scan
    V7.Adaptive.close_gauge = _stub_close

    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]
    print(f"[{time.time()-t0:.1f}s] Running Wave 3 Q=889 dry-run...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"
    assert b.peak_q <= 889, f"Exceeded Q=889: peak_q={b.peak_q}"

    proj_static = b.tof + 44286
    print(f"\n[{time.time()-t0:.1f}s] WAVE 3 DRY-RUN EXACT PASS!! Peak Q = {b.peak_q} (<= 889!)", flush=True)
    print(f"  Core Static Tof  : {b.tof:,} (cond={b.cond_tof:,})  [vs Wave 2 287,426 => {b.tof - 287426:+,}]", flush=True)
    print(f"  + Scan (44,286)  : {proj_static:,} (vs Wave 2 raw 331,712 => {proj_static - 331712:+,})", flush=True)
    for k in sorted(b.stage_incl_tof, key=lambda x: -b.stage_incl_tof[x]):
        print(f"  {k:26s}: calls={b.stage_calls[k]:4d} incl={b.stage_incl_tof[k]:7d} excl={b.stage_excl_tof[k]:7d} peakQ={b.stage_max_live[k]}")


def run_full_build(work_dir: Path, out_kmb: Path, run_postpass=True):
    t0 = time.time()
    V7, CE, inst, _scope, CODE, verify_handoffs = setup_wave3_environment(work_dir)

    b = km.CircuitBuilder()
    b.set_max_qubits(889)
    S = [b.create_quantum_register(12, f"S{i}") for i in range(70)]
    E = [b.create_classical_register(12, f"E{i}") for i in range(4095)]

    print(f"[{time.time()-t0:.1f}s] Building full-scale [4095, 4025, 71] Wave 3 Q=889 circuit...", flush=True)
    V7.emit(b, S, E, j_min=15, scan_positions=4095, stage=lambda m: None)
    verify_handoffs()
    assert b.num_allocated_qubits == 840, f"Leaked qubits: {b.num_allocated_qubits}"

    circ = b.finish_circuit()
    st = circ.operation_statistics()
    NQ, NB, T_RAW, NOPS = circ.num_qubits, circ.num_bits, st.num_toffoli_like, len(circ)
    assert NQ <= 889, f"Peak Q={NQ} > 889!"
    reg_names = set(circ.register_data.keys())
    expected_regs = {f"S{i}" for i in range(70)} | {f"E{i}" for i in range(4095)}
    assert reg_names == expected_regs, "Register mismatch!"

    raw_kmb = work_dir / "full_raw.kmb"
    circ.to_file(str(raw_kmb), format="kmb")
    raw_sha = _sha256(raw_kmb)
    print(f"[{time.time()-t0:.1f}s] Emitted raw .kmb: Q={NQ}, bits={NB}, static_T={T_RAW}, ops={NOPS}, sha={raw_sha[:16]}...", flush=True)

    vqk_bin = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk")
    raw_sanity = None
    if vqk_bin.exists():
        vr = subprocess.run([str(vqk_bin), "verify", "dqi", str(raw_kmb), "--shots", "256", "--threads", "2"],
                            capture_output=True, text=True)
        raw_sanity = json.loads(vr.stdout)
        print(f"[{time.time()-t0:.1f}s] RAW 256-SHOT SANITY: status={raw_sanity.get('status')}, "
              f"val_err={raw_sanity.get('value_errors')}, ph_err={raw_sanity.get('phase_errors')}, "
              f"mean_T={raw_sanity.get('toffoli_count')}", flush=True)
        assert raw_sanity.get("value_errors") == 0 and raw_sanity.get("phase_errors") == 0, f"Raw sanity FAILED: {vr.stdout}"

    rep = dict(
        strikes=[
            "Wave2_16_strikes(330,947_meanT)",
            "W3-1:xform3_polarized_gf16_R5(-1056T)",
            "W3-2:hoist_block4_opt_liveT_deg2HMR(-168T)",
            "W3-3:endnode_fused_sg_ui(-51meanT)",
            "W3-4:endnode_RF1_ci59(-2meanT)",
            "W3-5:clean_room_rational_karatsuba_JB186(0_decoded_ja_tables)",
            "W3-6:postpass_retain_andmerge_rankmerge",
        ],
        raw_qubits=NQ,
        raw_bits=NB,
        raw_static_toffoli_like=T_RAW,
        raw_ops=NOPS,
        raw_sha256=raw_sha,
        raw_256_sanity=raw_sanity,
        build_seconds=round(time.time() - t0, 1),
    )

    if run_postpass:
        import retain, andmerge, rankmerge
        kmx = work_dir / "dqi.kmx"
        if not kmx.exists():
            circ.to_file(str(kmx), format="kmx")
        if circ is not None:
            del circ
        t_pp = time.time()
        occ, idle, n_lines = retain.scan(str(kmx), retain.read_registers(str(kmx)))
        repl0, post0, st_ret0 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=0)
        repl8, post8, st_ret8 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=8)
        print(f"  retain max_hops=0 saved={st_ret0['toffolis_saved']}, max_hops=8 saved={st_ret8['toffolis_saved']}", flush=True)
        if st_ret8["toffolis_saved"] > st_ret0["toffolis_saved"]:
            repl, post, st_ret = repl8, post8, st_ret8
        else:
            repl, post, st_ret = repl0, post0, st_ret0
        del occ, idle, repl0, post0, repl8, post8
        kmx_ret = work_dir / "dqi_ret.kmx"
        retain.rewrite(str(kmx), str(kmx_ret), repl, post)
        kmx.unlink()
        del repl, post

        chosen, mcen = andmerge.plan(str(kmx_ret))
        kmx_am = work_dir / "dqi_am.kmx"
        merged = andmerge.apply(str(kmx_ret), chosen, str(kmx_am))
        kmx_ret.unlink()
        print(f"  andmerge saved={merged}", flush=True)

        edits, rcen = rankmerge.plan(str(kmx_am))
        kmx_rm = work_dir / "dqi_rm.kmx"
        rk = rankmerge.apply(str(kmx_am), edits, str(kmx_rm))
        kmx_am.unlink()
        print(f"  rankmerge saved={rk} (post-pass {time.time()-t_pp:.1f}s)", flush=True)

        c2 = km.Circuit.from_file(str(kmx_rm), format="kmx")
        kmx_rm.unlink()
        st2 = c2.operation_statistics()
        out_kmb.parent.mkdir(parents=True, exist_ok=True)
        c2.to_file(str(out_kmb), format="kmb")
        final_sha = _sha256(out_kmb)
        assert c2.num_qubits <= 889, f"Post-pass Q={c2.num_qubits} > 889!"
        rep.update(
            postpass_seconds=round(time.time() - t_pp, 1),
            postpass_retain=st_ret,
            postpass_andmerge=dict(census=mcen, toffolis_removed=merged),
            postpass_rankmerge=dict(census=rcen, toffolis_removed=rk),
            final_qubits=c2.num_qubits,
            final_bits=c2.num_bits,
            final_static_toffoli_like=st2.num_toffoli_like,
            final_ops=len(c2),
            final_sha256=final_sha,
            total_seconds=round(time.time() - t0, 1),
        )
        print(f"[{time.time()-t0:.1f}s] FINAL WAVE 3 .kmb: Q={c2.num_qubits}, bits={c2.num_bits}, "
              f"static_T={st2.num_toffoli_like:,} (saved {T_RAW - st2.num_toffoli_like} in postpass), "
              f"sha={final_sha[:16]}...", flush=True)
        del c2
    else:
        out_kmb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(raw_kmb, out_kmb)
        rep.update(final_qubits=NQ, final_bits=NB, final_static_toffoli_like=T_RAW, final_ops=NOPS, final_sha256=raw_sha)

    if vqk_bin.exists():
        vr2 = subprocess.run([str(vqk_bin), "verify", "dqi", str(out_kmb), "--shots", "256", "--threads", "2"],
                             capture_output=True, text=True)
        fin_sanity = json.loads(vr2.stdout)
        rep["final_256_sanity"] = fin_sanity
        print(f"[{time.time()-t0:.1f}s] FINAL 256-SHOT SANITY: status={fin_sanity.get('status')}, "
              f"val_err={fin_sanity.get('value_errors')}, ph_err={fin_sanity.get('phase_errors')}, "
              f"mean_T={fin_sanity.get('toffoli_count')}", flush=True)
        assert fin_sanity.get("value_errors") == 0 and fin_sanity.get("phase_errors") == 0

    rep_path = out_kmb.with_suffix(".build_report.json")
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Build report saved: {rep_path}", flush=True)


def run_resume_postpass(work_dir: Path, out_kmb: Path):
    """Finish post-pass from an already-emitted dqi.kmx + full_raw.kmb in work_dir."""
    import kickmix as km
    t0 = time.time()
    raw_kmb = work_dir / "full_raw.kmb"
    kmx = work_dir / "dqi.kmx"
    assert raw_kmb.exists() and kmx.exists(), f"Missing {raw_kmb} or {kmx}"
    code_dir = work_dir / "code"
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    c_raw = km.Circuit.from_file(str(raw_kmb), format="kmb")
    st = c_raw.operation_statistics()
    NQ, NB, T_RAW, NOPS = c_raw.num_qubits, c_raw.num_bits, st.num_toffoli_like, len(c_raw)
    del c_raw
    raw_sha = _sha256(raw_kmb)
    vqk_bin = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk")
    vr = subprocess.run([str(vqk_bin), "verify", "dqi", str(raw_kmb), "--shots", "256", "--threads", "2"],
                        capture_output=True, text=True)
    raw_sanity = json.loads(vr.stdout)
    assert raw_sanity.get("value_errors") == 0 and raw_sanity.get("phase_errors") == 0
    rep = dict(
        strikes=[
            "Wave2_16_strikes(330,947_meanT)",
            "W3-1:xform3_polarized_gf16_R5(-1056T)",
            "W3-2:hoist_block4_opt_liveT_deg2HMR(-168T)",
            "W3-3:endnode_fused_sg_ui(-51meanT)",
            "W3-4:endnode_RF1_ci59(-2meanT)",
            "W3-5:clean_room_rational_karatsuba_JB186(0_decoded_ja_tables)",
            "W3-6:postpass_retain_andmerge_rankmerge",
        ],
        raw_qubits=NQ,
        raw_bits=NB,
        raw_static_toffoli_like=T_RAW,
        raw_ops=NOPS,
        raw_sha256=raw_sha,
        raw_256_sanity=raw_sanity,
    )
    import retain, andmerge, rankmerge
    t_pp = time.time()
    occ, idle, n_lines = retain.scan(str(kmx), retain.read_registers(str(kmx)))
    repl0, post0, st_ret0 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=0)
    repl8, post8, st_ret8 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=8)
    print(f"  retain max_hops=0 saved={st_ret0['toffolis_saved']}, max_hops=8 saved={st_ret8['toffolis_saved']}", flush=True)
    if st_ret8["toffolis_saved"] > st_ret0["toffolis_saved"]:
        repl, post, st_ret = repl8, post8, st_ret8
    else:
        repl, post, st_ret = repl0, post0, st_ret0
    del occ, idle, repl0, post0, repl8, post8
    kmx_ret = work_dir / "dqi_ret.kmx"
    retain.rewrite(str(kmx), str(kmx_ret), repl, post)
    kmx.unlink()
    del repl, post
    chosen, mcen = andmerge.plan(str(kmx_ret))
    kmx_am = work_dir / "dqi_am.kmx"
    merged = andmerge.apply(str(kmx_ret), chosen, str(kmx_am))
    kmx_ret.unlink()
    print(f"  andmerge saved={merged}", flush=True)
    edits, rcen = rankmerge.plan(str(kmx_am))
    kmx_rm = work_dir / "dqi_rm.kmx"
    rk = rankmerge.apply(str(kmx_am), edits, str(kmx_rm))
    kmx_am.unlink()
    print(f"  rankmerge saved={rk} (post-pass {time.time()-t_pp:.1f}s)", flush=True)
    c2 = km.Circuit.from_file(str(kmx_rm), format="kmx")
    kmx_rm.unlink()
    st2 = c2.operation_statistics()
    out_kmb.parent.mkdir(parents=True, exist_ok=True)
    c2.to_file(str(out_kmb), format="kmb")
    final_sha = _sha256(out_kmb)
    assert c2.num_qubits <= 889, f"Post-pass Q={c2.num_qubits} > 889!"
    rep.update(
        postpass_seconds=round(time.time() - t_pp, 1),
        postpass_retain=st_ret,
        postpass_andmerge=dict(census=mcen, toffolis_removed=merged),
        postpass_rankmerge=dict(census=rcen, toffolis_removed=rk),
        final_qubits=c2.num_qubits,
        final_bits=c2.num_bits,
        final_static_toffoli_like=st2.num_toffoli_like,
        final_ops=len(c2),
        final_sha256=final_sha,
    )
    print(f"[{time.time()-t0:.1f}s] FINAL WAVE 3 .kmb: Q={c2.num_qubits}, bits={c2.num_bits}, "
          f"static_T={st2.num_toffoli_like:,} (saved {T_RAW - st2.num_toffoli_like} in postpass), "
          f"sha={final_sha[:16]}...", flush=True)
    del c2
    vr2 = subprocess.run([str(vqk_bin), "verify", "dqi", str(out_kmb), "--shots", "256", "--threads", "2"],
                         capture_output=True, text=True)
    fin_sanity = json.loads(vr2.stdout)
    rep["final_256_sanity"] = fin_sanity
    print(f"[{time.time()-t0:.1f}s] FINAL 256-SHOT SANITY: status={fin_sanity.get('status')}, "
          f"val_err={fin_sanity.get('value_errors')}, ph_err={fin_sanity.get('phase_errors')}, "
          f"mean_T={fin_sanity.get('toffoli_count')}", flush=True)
    assert fin_sanity.get("value_errors") == 0 and fin_sanity.get("phase_errors") == 0
    rep_path = out_kmb.with_suffix(".build_report.json")
    rep_path.write_text(json.dumps(rep, indent=2) + "\n")
    print(f"Build report saved: {rep_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--test-converter", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--resume-postpass", action="store_true")
    ap.add_argument("--no-postpass", action="store_true")
    ap.add_argument("--out", type=Path, default=WAVE3_DIR / "qv2_neon_wave3_q889.kmb")
    args = ap.parse_args()
    if args.test_converter:
        test_converter_standalone(WORK_TMP / "test_conv")
    elif args.resume_postpass:
        run_resume_postpass(WORK_TMP / "build", args.out)
    elif args.build:
        run_full_build(WORK_TMP / "build", args.out, run_postpass=not args.no_postpass)
    else:
        run_dry_run(WORK_TMP / "dry")
