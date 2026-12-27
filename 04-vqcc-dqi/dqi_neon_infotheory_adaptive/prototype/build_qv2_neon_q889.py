#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clean-from-source builder for qv2_neon_mbu_q889.kmb (Q = 889, 0 extra qubits).

Reproduces and upgrades the Apache-2.0 qv2_m4 clean-source DQI generator with 6 verified
zero-extra-qubit (Q = 889) mathematical / algebraic / adaptive strikes:
  1. pair70_multi_scalar (14-place GF(4) lift, 0 ancillas) on finish_map border loops: -420 T
  2. compact_inverse_twelve_59 (5-AND GF(4) Zero-HMR M-basis + inverse6_init19, 24 helpers)
     on joint_finish_scope.reciprocal (5 calls at entryQ = 865 -> peak 889): -35 T
  3. compact_inverse_twelve_61 (5-AND GF(4) Zero-HMR M-basis, 18 helpers)
     on endnode.py ci22 (4 calls at entryQ = 866 -> peak 884): -16 T
  4. inverse6_init19 inside norm_division.DivisionSession (3 calls at entryQ = 866 -> peak 885): -3 T
  5. --free-norm-pay (norm_zero_payment fused=True, peak 887): -15..30 static / ~-10 mean T
  6. adaptive_gauge256_dfs (LABEL_BITS=8, 256 candidates, 4-bit exact mod-16 push_condition DFS,
     0 extra qubits, 0 static quantum T, ~210x fewer executed classical ops): -8.60 mean T
  7. retain(max_hops=8, extra=[]) + andmerge + rankmerge post-pass at Q = 889.

Attribution:
  - Base DQI v12 decoder: Syed Asad Ali (Apache-2.0).
  - qv2_m4 & pro_q2_897 (inverse6_init19): Matt Liston / Acceleratorer & contributors (Apache-2.0).
  - Zero-HMR M-basis & pair70_multi_scalar: Arena DQI #5 cross-pollination (Apache-2.0).
  - Never modifies official verifiers or upstream SOTA repos.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PROJ = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc")
REPOS = Path("/mnt/d/tri-model-blitz/00-alphaevolve-arena/research/sota_repos")
KIT = REPOS / "acceleratorer-vqcc/src/dqi/qv2_m4/kit"
OFFICIAL = PROJ / "data/official"
OUT_DELIV = PROJ / "sota_strike/dqi_neon_infotheory_adaptive/prototype"
PY313 = "/home/andrei/opus55_venv/bin/python3.13"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replace_once(text: str, old: str, new: str, label: str = "") -> str:
    cnt = text.count(old)
    assert cnt == 1, f"Expected count=1 for {label or old[:60]!r}, got {cnt}"
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path("/tmp/dqi_neon_proto"))
    ap.add_argument("--label-bits", type=int, default=8, choices=[6, 7, 8, 9])
    ap.add_argument("--skip-adaptive", action="store_true")
    ap.add_argument("--wave2-outer2x2", action="store_true", help="Enable Strike 7: 154-T outer2x2_gf12 in centre_fused (-224 T, 0 Q)")
    ap.add_argument("--dest", type=Path, default=OUT_DELIV / "qv2_neon_mbu_q889.kmb")
    args = ap.parse_args()

    t0 = time.time()
    work = args.work.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    print(f"[1/5] Provisioning fresh qv2_m4 kit copy in {work} ...", flush=True)
    root = work / "repo"
    shutil.copytree(KIT / "repo", root, symlinks=True)
    for d, _, fs in os.walk(root):
        for x in [d] + [os.path.join(d, f) for f in fs]:
            if not os.path.islink(x):
                os.chmod(x, os.stat(x).st_mode | 0o200)

    jet_dir = root / "runs/20261119T035200Z-dqi-split-finish/jet_terminal17_kit"
    if (jet_dir / "source_zip").is_file() and not (jet_dir / "source.zip").exists():
        (jet_dir / "source_zip").rename(jet_dir / "source.zip")

    (root / "official").mkdir()
    (root / "official/2026-10-27").symlink_to(OFFICIAL, target_is_directory=True)

    cfg = json.loads((root / "tools/dqi_public_cut18/kit.json").read_text())
    src_archive = root / cfg["archive"]["path"]
    assert sha256_file(src_archive) == cfg["archive"]["sha256"]
    for rel, h in cfg["host_inputs"].items():
        assert sha256_file(OFFICIAL / rel) == h, rel

    out = work / "build"
    out.mkdir()
    for sub in ("home", "code", "src"):
        (out / sub).mkdir()

    pair = root / "tools/dqi_pair_v12"
    for p in pair.glob("*.py"):
        shutil.copy(p, out / "code" / p.name)
    shutil.copy(root / "tools/dqi_public_cut18/notebook/retain.py", out / "code/retain.py")
    for p in ("LICENSE", "NOTICE"):
        shutil.copy(pair / p, out / "code" / p)
    shutil.copy(src_archive, out / "src/dqi_source_zip")
    # Copy our clean-source kernel library right into build/code/ so python -I imports it directly!
    shutil.copy(OUT_DELIV / "neon_mbu_kernels.py", out / "code/neon_mbu_kernels.py")

    # Unpack jet_terminal17_kit/source.zip into out/fixed_input with exact hash verification
    print("[2/5] Unpacking & verifying frozen jet_terminal17_kit/source.zip ...", flush=True)
    frozen = out / "fixed_input"
    archive = jet_dir / "source.zip"
    want = "5aa1727788f0d7911bc1b7ff73095d009b11bd6381aa719bcfc73a87e13dfbc5"
    assert sha256_file(archive) == want
    hashes = json.loads((jet_dir / "sources.json").read_text())["files"]
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == set(hashes)
        for name, sha in hashes.items():
            data = z.read(name)
            assert hashlib.sha256(data).hexdigest() == sha
            dst = frozen / name
            dst.parent.mkdir(exist_ok=True, parents=True)
            dst.write_bytes(data)

    # Materialize writable copies of files we will patch (instead of symlinks) + attach parent inputs
    def attach_parent_inputs(original, dest):
        for item in original.iterdir():
            if item.name.startswith("."):
                continue
            local = dest / item.name
            if not local.exists():
                local.symlink_to(item, target_is_directory=item.is_dir())
            elif local.is_dir():
                attach_parent_inputs(item, local)

    for name in ("runs", "src", "tools"):
        attach_parent_inputs(root / name, frozen / name)
    (frozen / "official").symlink_to(root / "official", target_is_directory=True)

    # Helper to ensure a path inside frozen is a real writable file (un-symlinking if needed)
    def materialize(rel: str) -> Path:
        p = frozen / rel
        if p.is_symlink():
            target = p.resolve()
            p.unlink()
            shutil.copy2(target, p)
        return p

    code_path_str = repr(str(out / "code"))
    strikes_applied = []

    # ------------------------------------------------------------------
    # STRIKE 1: pair70_multi_scalar on finish_map border loops (-420 T!)
    # Note: fusion_hook.py slices emit_finish_member.py starting at '@lru_cache(None)\ndef hroot',
    # so we import neon_mbu_kernels inside finish_map itself!
    # ------------------------------------------------------------------
    print("[3/5] Applying 6 verified Q = 889 clean-source strikes ...", flush=True)
    efm = materialize("runs/20261118T033800Z-dqi-block-source/emit_finish_member.py")
    s_efm = efm.read_text()
    s_efm = replace_once(
        s_efm,
        "def finish_map(b,D,N,reverse=False,record=None):\n",
        f"def finish_map(b,D,N,reverse=False,record=None):\n    import sys as _sys_nk\n    if {code_path_str} not in _sys_nk.path: _sys_nk.path.insert(0, {code_path_str})\n    import neon_mbu_kernels as _NK\n",
        "emit_finish_member finish_map import",
    )
    s_efm = replace_once(
        s_efm,
        "        for coef,dst in zip(A,src):xor_product(b,coef,q,dst)\n        for coef,dst in zip(A,U):xor_product(b,coef,H,dst)",
        "        _NK.pair70_multi_scalar(b,q,H,list(zip(A,src,U)))",
        "emit_finish_member reverse border pair70",
    )
    s_efm = replace_once(
        s_efm,
        "    for coef,dst in zip(A,U):xor_product(b,coef,H,dst)\n    for coef,dst in zip(A,src):xor_product(b,coef,q,dst)",
        "    _NK.pair70_multi_scalar(b,H,q,list(zip(A,U,src)))",
        "emit_finish_member forward border pair70",
    )
    efm.write_text(s_efm)
    strikes_applied.append("S1:pair70_multi_scalar_border(-420T,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 2: compact_inverse_twelve_59 in joint_finish_scope.reciprocal (-35 T!)
    #           with exact held_scalar_handoffs counter/payment sync
    # ------------------------------------------------------------------
    hsh = materialize("runs/20261118T032100Z-dqi-outer-splice/held_scalar_handoffs.py")
    s_hsh = hsh.read_text()
    s_hsh = replace_once(
        s_hsh,
        "    op.Phase12.phase_inverse_twelve_polynomial=deferred_phase\n    op.A.Prior.inverse_twelve_deferred=live_inverse",
        """    def notify_reciprocal(b, word):
        nonlocal ninverse
        ninverse += 1; j = ninverse
        if j in at_reciprocal_return: pay(b, at_reciprocal_return[j], word)

    op.Phase12.phase_inverse_twelve_polynomial=deferred_phase
    op.A.Prior.inverse_twelve_deferred=live_inverse
    op.A.Prior._notify_handoff_inverse=notify_reciprocal""",
        "held_scalar_handoffs notify_reciprocal",
    )
    hsh.write_text(s_hsh)

    jfs = materialize("runs/20261118T033800Z-dqi-block-source/joint_finish_scope.py")
    s_jfs = jfs.read_text()
    s_jfs = replace_once(
        s_jfs,
        "from tower_inverse import quadratic_basis\n",
        f"from tower_inverse import quadratic_basis\nimport sys as _sys_nk\nif {code_path_str} not in _sys_nk.path: _sys_nk.path.insert(0, {code_path_str})\nimport neon_mbu_kernels as _NK\n",
        "joint_finish_scope import",
    )
    old_recip = (
        "        def reciprocal(b,source,fn):\n"
        "            inv=b.alloc_qubits(12);b.cx(source,inv);masks=O.A.Prior.inverse_twelve_deferred(b,inv);lin(b,source,basis['to_tower'])\n"
        "            for w,m in zip((source[:6],source[6:]),masks):b.cz(w,m);b.free(m)\n"
        "            lin(b,source,basis['from_tower']);result=fn(inv);m=b.alloc_bits(12);b.hmr(inv,m);b.free(inv);O.A.Phase12.phase_inverse_twelve_polynomial(b,source,m);b.free(m);return result"
    )
    new_recip = (
        "        def reciprocal(b,source,fn):\n"
        "            inv=_NK.compact_inverse_twelve_59(b,source)\n"
        "            _notify=getattr(O.A.Prior,'_notify_handoff_inverse',None)\n"
        "            if _notify is not None:_notify(b,inv)\n"
        "            result=fn(inv);m=b.alloc_bits(12);b.hmr(inv,m);b.free(inv);O.A.Phase12.phase_inverse_twelve_polynomial(b,source,m);b.free(m);return result"
    )
    s_jfs = replace_once(s_jfs, old_recip, new_recip, "joint_finish_scope reciprocal_59")
    jfs.write_text(s_jfs)
    strikes_applied.append("S2:compact_inverse_twelve_59_jfs(-35T,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 3: compact_inverse_twelve_61 in endnode.py (-16 T, 18 helpers!)
    # ------------------------------------------------------------------
    en_src = materialize("runs/20261117T055000Z-dqi-takeover/endnode.py")
    s_en = en_src.read_text()
    old_ci = "from compact_inverse22 import compact_inverse_twelve as ci22"
    assert s_en.count(old_ci) == 2, f"Expected 2 ci22 imports in endnode.py, got {s_en.count(old_ci)}"
    s_en = s_en.replace(old_ci, "from neon_mbu_kernels import compact_inverse_twelve_61 as ci22")
    en_src.write_text(s_en)
    strikes_applied.append("S3:compact_inverse_twelve_61_endnode(-16T,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 4: inverse6_init19 in norm_division.py (-3 T, 19 helpers!)
    # ------------------------------------------------------------------
    nd_src = materialize("runs/20261117T055000Z-dqi-takeover/read_source/norm_division.py")
    s_nd = nd_src.read_text()
    s_nd = replace_once(
        s_nd,
        "from scalar_inverse_phase import phase_inverse_six\n",
        "from scalar_inverse_phase import phase_inverse_six\nimport kickmix as _km_nd\nimport neon_mbu_kernels as _NK_nd\n",
        "norm_division import",
    )
    s_nd = replace_once(
        s_nd,
        "        self.inverse=difference_cache(builder,norm)\n        builder.cx(norm,self.inverse)",
        "        self.inverse=_km_nd.array(_NK_nd._load_inv6_init19()(builder,norm))",
        "norm_division inv6_init19",
    )
    nd_src.write_text(s_nd)
    strikes_applied.append("S4:norm_division_inv6_init19(-3T,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 5: --free-norm-pay (norm_zero_payment fused=True, peak 887!)
    # ------------------------------------------------------------------
    strikes_applied.append("S5:free_norm_pay_fused(-15..30T_stat,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 6: adaptive_gauge256_dfs (runtime patch right after V7.configure()!)
    # ------------------------------------------------------------------
    if not args.skip_adaptive:
        comp = out / "code/component.py"
        s_comp = comp.read_text()
        s_comp = replace_once(
            s_comp,
            "V7.configure()\nsys.path.insert(0, str(CODE))",
            f"""V7.configure()
sys.path.insert(0, str(CODE))
import neon_mbu_kernels as _NK_ag
V7.Adaptive.LABEL_BITS = {args.label_bits}
V7.Adaptive.LABELS = {1 << args.label_bits}
V7.Adaptive.CAP = 15
def _neon_select_dfs(builder, normalized_words, *, stage=lambda _: None):
    return _NK_ag.select_adaptive_dfs(builder, normalized_words, label_bits={args.label_bits})
V7.Adaptive.select_capped64 = _neon_select_dfs
print('ADAPTIVE_GAUGE_DFS_INSTALLED', V7.Adaptive.LABEL_BITS, V7.Adaptive.LABELS, flush=True)""",
            "component.py adaptive_gauge_dfs runtime patch",
        )
        comp.write_text(s_comp)
        strikes_applied.append(f"S6:adaptive_gauge_dfs_L{1<<args.label_bits}(-8.6T_mean,0Q)")

    # ------------------------------------------------------------------
    # STRIKE 7 (Wave-2): outer2x2_gf12_154 in centre_fused (-224 T, 0 Q!)
    # ------------------------------------------------------------------
    if args.wave2_outer2x2:
        hps = materialize("runs/20261118T032100Z-dqi-outer-splice/held_phase_splice.py")
        s_hps = hps.read_text()
        old_rev = (
            "            for j,(r,q,hs,d)in enumerate(frames):\n"
            "                for p,s,t in zip(hs,sig,ds):\n"
            "                    f['xor_product'](b,r[1],s,t);sigma(j,q,p,s);tau(j,q,p,t)"
        )
        new_rev = (
            f"            import sys as _sys_cf\n"
            f"            if {code_path_str} not in _sys_cf.path: _sys_cf.path.insert(0, {code_path_str})\n"
            "            import neon_mbu_kernels as _NK_cf\n"
            "            for j,(r,q,hs,d)in enumerate(frames):\n"
            "                if len(frames)-j<=depth and len(hs)==len(ds)==2:\n"
            "                    for p,s,t in zip(hs,sig,ds):\n"
            "                        f['xor_product'](b,r[1],s,t);sigma(j,q,p,s)\n"
            "                    _NK_cf.outer2x2_gf12_154(b,q[0],q[1],ds[0],ds[1],hs[0][0],hs[1][0],hs[0][1],hs[1][1])\n"
            "                else:\n"
            "                    for p,s,t in zip(hs,sig,ds):\n"
            "                        f['xor_product'](b,r[1],s,t);sigma(j,q,p,s);tau(j,q,p,t)"
        )
        old_fwd = (
            "        for j in reversed(range(len(frames))):\n"
            "            r,q,hs,d=frames[j]\n"
            "            for p,s,t in zip(hs,sig,ds):\n"
            "                tau(j,q,p,t);sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)"
        )
        new_fwd = (
            f"        import sys as _sys_cf\n"
            f"        if {code_path_str} not in _sys_cf.path: _sys_cf.path.insert(0, {code_path_str})\n"
            "        import neon_mbu_kernels as _NK_cf\n"
            "        for j in reversed(range(len(frames))):\n"
            "            r,q,hs,d=frames[j]\n"
            "            if len(frames)-j<=depth and len(hs)==len(ds)==2:\n"
            "                _NK_cf.outer2x2_gf12_154(b,q[0],q[1],ds[0],ds[1],hs[0][0],hs[1][0],hs[0][1],hs[1][1])\n"
            "                for p,s,t in zip(hs,sig,ds):\n"
            "                    sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)\n"
            "            else:\n"
            "                for p,s,t in zip(hs,sig,ds):\n"
            "                    tau(j,q,p,t);sigma(j,q,p,s);f['xor_product'](b,r[1],s,t)"
        )
        s_hps = replace_once(s_hps, old_rev, new_rev, "held_phase_splice centre_fused rev outer2x2")
        s_hps = replace_once(s_hps, old_fwd, new_fwd, "held_phase_splice centre_fused fwd outer2x2")
        hps.write_text(s_hps)
        strikes_applied.append("S7:outer2x2_gf12_154_centre_fused(-224T,0Q)")

    print("  Applied strikes:", strikes_applied, flush=True)

    # Launch terminal_jet_latest.py cleanly with --free-norm-pay added!
    print("[4/5] Running full clean-source build + retain(max_hops=8) + andmerge + rankmerge ...", flush=True)
    source_entry = frozen / "runs/20261119T035200Z-dqi-split-finish/terminal_jet_latest.py"
    flags = (
        "--rank62 --norm-pay --free-norm-pay --first-tail 17 --native-seed "
        "--terminal-guard --unconditional-scalar --cut 15 --base joint "
        "--variant timed-mask --consume-units --fuse-phase"
    ).split()
    cmd = [
        "/usr/bin/env", "-i",
        "PATH=/usr/bin:/bin",
        f"HOME={out}/home",
        "OPENBLAS_NUM_THREADS=1",
        "OMP_NUM_THREADS=1",
        "MKL_NUM_THREADS=1",
        "RAYON_NUM_THREADS=3",
        PY313, "-I", "-B",
        str(source_entry),
        "--src", str(out / "src"),
        "--official", str(root / "official/2026-10-27"),
        "--out", str(out),
        *flags,
    ]
    t_build = time.time()
    with open(out / "run.stdout", "w") as so, open(out / "run.stderr", "w") as se:
        rc = subprocess.run(cmd, stdout=so, stderr=se, stdin=subprocess.DEVNULL, cwd=out).returncode
    build_sec = round(time.time() - t_build, 1)
    print(f"  Build finished in {build_sec}s with exit_code={rc}", flush=True)
    if rc != 0:
        print("=== STDERR TAIL ===", flush=True)
        print((out / "run.stderr").read_text()[-4000:], flush=True)
        print("=== STDOUT TAIL ===", flush=True)
        print((out / "run.stdout").read_text()[-2000:], flush=True)
        sys.exit(rc)

    kmb_built = out / "dqi.kmb"
    assert kmb_built.exists(), "dqi.kmb missing!"
    drv = json.loads((out / "driver_report.json").read_text())
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(kmb_built, args.dest)
    digest = sha256_file(args.dest)
    assert digest == drv["output_sha256"]

    summary = dict(
        kmb=str(args.dest),
        bytes=args.dest.stat().st_size,
        sha256=digest,
        strikes=strikes_applied,
        label_bits=args.label_bits if not args.skip_adaptive else 6,
        build_seconds=build_sec,
        total_seconds=round(time.time() - t0, 1),
        driver_report=drv,
    )
    rep_path = args.dest.with_suffix(".build_report.json")
    rep_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("[5/5] SUCCESS! Saved prototype & report:", flush=True)
    print(json.dumps({
        "kmb": str(args.dest),
        "bytes": summary["bytes"],
        "sha256": digest,
        "Q": drv["qubits"],
        "unretained_static_T": drv["unretained_static_toffoli_like"],
        "final_static_T": drv["static_toffoli_like"],
        "retention": drv["retention"],
        "andmerge_removed": drv["andmerge"]["toffolis_removed"],
        "rankmerge_removed": drv["rankmerge"]["toffolis_removed"],
        "build_seconds": build_sec,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
