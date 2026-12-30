# SPDX-License-Identifier: Apache-2.0
"""#169 compiler. Uses the local Apache #166 CLI schema and #153 verifier."""
from common import *
from match169 import refit,solve12
from joint import joint,collapse
from verify153 import prove_symbolic,decode_kmb
from cache169 import compile_cache89_153 as order_cache
from fold169 import qfold
from peel169 import peel18
_cache={}
def _key(x,y):return g.sha256_bytes(x.tobytes()+y.tobytes())
def optimize169(w,tree,selected,j=5):
    if j!=5 or w.shape!=(1473,75):
        return optimize_words_with_deadcells_v166(w,tree,selected,j)
    dead=compute_givens_deadmask(w,tree)
    result=w.copy()
    changes=[]
    shapes=[inspect_batch_v166(*pair(w,k)) for k in range(15)]
    for k in selected:
        sh=shapes[k]
        if k not in (4,5,7,8,10,12,14) or sh['n_planted_high']!=5:continue
        odd=k<9
        if (sh['L'],sh['m'])!=((15,20) if odd else (12,16)):continue
        if any(shapes[t]['m']!=30 for t in (k-1,k+1) if t<15 and (not odd or t not in (4,5,7,8))):continue
        candidates=[collapse(result,dead,k)] if odd else refit(result,dead,k)
        for ii,alt in enumerate(candidates):
            x,y=pair(alt,k)
            out=joint(x,y) if odd else solve12(x,y)
            if out is None:continue
            nq,ops=decode_kmb(out[0])
            prove_symbolic(ops,nq,x,y,mode=out[2])
            _cache[_key(x,y)]=out
            changes.append(dict(k=k,variant=ii,engine=out[1]['engine']))
            result=alt
            break
    assert not np.any((result!=w)&~dead)
    assert np.array_equal(dead,compute_givens_deadmask(result,tree))
    assert not np.any(((w^result)^((w^result)>>1))&32)
    def unit(t):
        u=dm.reconstruct_u_vectors(t.astype(float)/64.,tree)
        return u/np.linalg.norm(u,axis=1,keepdims=True)
    err=float(np.max(np.abs(unit(w)-unit(result))))
    assert err<1e-14
    return result,dict(n_changed_cells=int(np.sum(w!=result)),n_dead_total=int(dead.sum()),max_u_diff=err,batches_optimized=changes)

def compile_best_hybrid_loader_v169(prev,nxt,**kw):
    info=inspect_batch_v166(prev,nxt)
    mode=kw.get('mode','auto')
    def wrap(out):
        raw,meta,vm=out
        meta=dict(meta,detected_structure=info)
        return raw,meta,vm,info
    if mode=='auto':
        key=_key(prev,nxt)
        if key in _cache:return wrap(_cache[key])
        # Exact endpoint memoization only. Reject corrupted or mismatched cached bytes.
        matches=[]
        for file in (g.WORK_DIR/'bench').glob('*.json'):
            rec=json.loads(file.read_text())
            v=rec['verify']
            if v['A']!=len(nxt) or v['delta_sha256']!=g.sha256_bytes((prev^nxt).tobytes()):continue
            with np.load(file.with_suffix('.npz')) as ep:
                if not(np.array_equal(prev,ep['prev']) and np.array_equal(nxt,ep['nxt'])):continue
            raw=file.with_suffix('.kmb').read_bytes()
            assert g.sha256_bytes(raw)==v['sha256']
            meta=dict(rec['meta'],expected_one_way=v['expected_one_way'],ccx=v['ccx'],ccz_if=v['ccz_if'],memo=file.stem)
            matches.append((raw,meta,v['mode']))
        if matches and not kw.get('deep'):
            return wrap(min(matches,key=lambda z:z[1]['expected_one_way']))
        if len(prev)<=1297 and len(prev)>1024 and (info["L"],info["m"],info["n_planted_high"])==(15,18,5):
            out=peel18(prev,nxt)
            if out is not None:
                nq,ops=decode_kmb(out[0])
                prove_symbolic(ops,nq,prev,nxt,mode=out[2])
                matches.append(out)
        if len(prev)==1473 and info['n_planted_high']==5:
            if (info['L'],info['m'])==(15,20):
                out=joint(prev,nxt)
                if out:return wrap(out)
            if (info['L'],info['m'])==(12,16):
                out=solve12(prev,nxt)
                if out:return wrap(out)
            if info['m']==30:
                try:
                    out=order_cache(prev,nxt,mode='planted',n_pref_lock=11,seed=kw.get('seed',169),dt_targets=[18,16],prefix_budget=kw.get('prefix_budget',150000000))
                    if out[1]['expected_one_way']<=270:return wrap(out)
                    matches.append(out)
                except (AssertionError,ValueError):pass
        if kw.get('deep') and info['L']==15 and info['m'] in (18,20,30) and info['n_planted_high']==5 and len(prev)>1024:
            try:
                out=qfold(prev,nxt)
                if out:
                    nq,ops=decode_kmb(out[0])
                    prove_symbolic(ops,nq,prev,nxt,mode=out[2])
                    matches.append(out)
            except (AssertionError,ValueError):pass
        matches.append(compile_best_hybrid_loader_v166(prev,nxt,**kw)[:3])
        return wrap(min(matches,key=lambda z:z[1]['expected_one_way']))
    return compile_best_hybrid_loader_v166(prev,nxt,**kw)
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="V10-TITAN #169 Unified Production Hybrid Compiler")
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--j", type=int, default=5)
    ap.add_argument("--mode", choices=["auto", "strict", "sign", "planted"], default="auto")
    ap.add_argument("--batches", default="all")
    ap.add_argument("--gl11-shears", type=int, default=2)
    ap.add_argument("--prefix-budget", type=int, default=150_000_000)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--no-deadcells", action="store_true", help="Disable exact 0.000 mHa Givens dead-cell exploitation")
    ap.add_argument("--reuse-from-zip", default=None, help="Optionally reuse verified untouched .kmb files from input zip")
    ap.add_argument("--seed", type=int, default=166)
    ap.add_argument("--verify-shots", type=int, default=64)
    ap.add_argument("--official-verify", action="store_true")
    ap.add_argument("--emit-zip", default=None)
    ap.add_argument("--shape", default=None)
    ap.add_argument("--lam", type=float, default=46.94)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    inp = g.ensure_clean_path(args.input)
    out_dir = Path(args.out).resolve()
    assert out_dir.is_relative_to(g.WORK_DIR), f"Refusing to write outside #169 workdir: {out_dir}"
    out_dir.mkdir(parents=True, exist_ok=True)

    words_orig, fac_arrays, inferred_shape = load_candidate_input(inp)
    a, n_angles = words_orig.shape
    j = args.j
    n_batches = (n_angles + j - 1) // j
    selected = parse_batches(args.batches, n_batches)

    shape_rbc = inferred_shape
    if args.shape:
        r_s, b_s, c_s = map(int, args.shape.split("/"))
        shape_rbc = (r_s, b_s, c_s)

    # Step 1: Exact 0.000000 mHa Givens Dead-Cell Collapse (when tree_edges available & not disabled!)
    deadcell_summary = None
    words = words_orig.copy()
    if args.mode == "auto" and (not args.no_deadcells) and fac_arrays is not None and "tree_edges" in fac_arrays:
        tree = np.asarray(fac_arrays["tree_edges"], dtype=np.int64)
        words, deadcell_summary = optimize169(words_orig, tree, selected, j=j)
        print(
            f"[v10_compiler_v169] DEAD-CELL COLLAPSE (0.000000 mHa): "
            f"changed={deadcell_summary['n_changed_cells']}/{deadcell_summary['n_dead_total']} "
            f"max_U_diff={deadcell_summary['max_u_diff']:.3e} batches={[b['k'] for b in deadcell_summary['batches_optimized']]}",
            flush=True,
        )
        if deadcell_summary["n_changed_cells"] > 0:
            fac_arrays = dict(fac_arrays)
            fac_arrays["angle_words"] = words
            if "U" in fac_arrays and "W" in fac_arrays:
                u_new = dm.reconstruct_u_vectors(words.astype(np.float64) / 64.0, tree)
                u_new /= np.linalg.norm(u_new, axis=1, keepdims=True)
                fac_arrays["U"] = u_new[76:].reshape(*fac_arrays["W"].shape[:2], 76)

    # Optional reuse of untouched .kmb loaders from a verified zip (ONLY if prev & nxt are BIT-IDENTICAL!)
    reuse_kmbs: dict[int, bytes] = {}
    if args.reuse_from_zip and args.mode == "auto":
        rzp = g.ensure_clean_path(args.reuse_from_zip)
        reuse_words=load_candidate_input(rzp)[0]
        if not np.array_equal(reuse_words,words_orig):raise ValueError("Reuse archive has different endpoints")
        with zipfile.ZipFile(rzp, "r") as zf:
            for k in range(n_batches):
                nm = f"angle_k_{k}.kmb"
                if nm in zf.namelist():
                    reuse_kmbs[k] = zf.read(nm)

    records = []
    kmbs_emitted: list[bytes] = []
    kmb_paths: list[Path] = []
    for k in selected:
        prev = np.zeros((a, j), dtype=np.uint8)
        prev_o = np.zeros((a, j), dtype=np.uint8)
        if k > 0:
            prev[:, : words[:, j * (k - 1) : j * k].shape[1]] = words[:, j * (k - 1) : j * k]
            prev_o[:, : words_orig[:, j * (k - 1) : j * k].shape[1]] = words_orig[:, j * (k - 1) : j * k]
        nxt = np.zeros((a, j), dtype=np.uint8)
        nxt_o = np.zeros((a, j), dtype=np.uint8)
        nxt[:, : words[:, j * k : j * (k + 1)].shape[1]] = words[:, j * k : j * (k + 1)]
        nxt_o[:, : words_orig[:, j * k : j * (k + 1)].shape[1]] = words_orig[:, j * k : j * (k + 1)]

        kmb_file = out_dir / f"angle_k_{k}.kmb"
        tk = time.monotonic()

        # Check if untouched and reusable from verified input zip
        if k in reuse_kmbs and np.array_equal(prev, prev_o) and np.array_equal(nxt, nxt_o):
            raw = reuse_kmbs[k]
            info = inspect_batch_v166(prev, nxt)
            vmode = "trajectory" if (info["n_planted_high"] > 0 and k > 0) else ("sign" if (info["zero_carrier"] and k > 0) else "strict")
            ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"v166-reuse-B{k}", repeats=16) if args.verify_shots > 0 else None
            if ver is not None and ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11:
                kmb_file.write_bytes(raw)
                kmbs_emitted.append(raw)
                kmb_paths.append(kmb_file)
                exp_v = float(ver["expected_one_way"])
                meta = dict(engine="reused_verified_zip", expected_one_way=exp_v, ccx=int(ver["ccx"]), ccz_if=int(ver.get("ccz_if", 0)))
                print(f"  B{k:2d} [REUSED VERIFIED ZIP     ] exp={exp_v:6.2f} obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']}", flush=True)
                records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
                continue

        raw, meta, vmode, info = compile_best_hybrid_loader_v169(
            prev, nxt, mode=args.mode, n_gl11=args.gl11_shears,
            seed=args.seed + 17 * k, prefix_budget=args.prefix_budget,
            fast=args.fast, deep=args.deep,
        )
        kmb_file.write_bytes(raw)
        kmbs_emitted.append(raw)
        kmb_paths.append(kmb_file)

        ver = None
        if args.verify_shots > 0:
            reps = 16 if args.verify_shots >= 64 else min(16, max(4, args.verify_shots // 4))
            ver = verify_single_kmb(raw, prev, nxt, mode=vmode, salt=f"v166-B{k}", repeats=reps)
            assert (
                ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0
                and ver["mutations_rejected"] >= 11 and ver["word_errors"] == 0
                and ver["phase_errors"] == 0 and ver["selection_errors"] == 0 and ver["scratch_errors"] == 0
            )
        raced_s = ",".join(f"{c['engine']}:{c['exp']:.1f}" for c in meta.get("all_candidate_costs", []))
        print(
            f"  B{k:2d} [{info['batch_class']:23s}] m={info['m']:2d} L={info['L']:2d} -> "
            f"{meta['engine']:22s} exp={meta['expected_one_way']:6.2f} "
            + (f"obs={ver['observed_mean_one_way']:.5f} Q={ver['qubits']} mut={ver['mutations_rejected']} " if ver else "")
            + f"[{raced_s}] {time.monotonic()-tk:.1f}s rss={g.peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        records.append(dict(k=k, kmb=kmb_file.name, mode=vmode, structure=info, meta=meta, verify=ver))
        gc.collect()

    is_full_family = (selected == list(range(n_batches)))
    sub_npz_out = None
    tree_out = None
    if fac_arrays is not None and is_full_family:
        sub_npz_out = out_dir / "submission.npz"
        tree_out = out_dir / "tree_edges.npy"
        np.savez(sub_npz_out, **fac_arrays)
        np.save(tree_out, np.asarray(fac_arrays["tree_edges"], dtype=np.int64))

    family_ver = None
    if is_full_family and args.verify_shots > 0:
        family_ver = verify_family_64shot(
            kmbs_emitted, words, j=j, salt_prefix="V166-FAM", repeats=16,
            sub_npz=sub_npz_out, tree_edges=tree_out,
        )
        print(
            f"[v10_compiler_v169] FULL {n_batches}-LOADER 64-SHOT FAMILY VERIFIED: "
            f"exp={family_ver['expected_one_way_pass']:.2f} obs={family_ver['observed_mean_one_way_pass']:.5f} "
            f"Q={family_ver['max_qubits']} z_pow={family_ver['z_pow']} errs=0 rss={family_ver['peak_rss_mb']}MB",
            flush=True,
        )

    official_ver = None
    if args.official_verify and sub_npz_out is not None and is_full_family:
        gc.collect()
        official_ver = run_official_windows_verifier_subprocess(
            out_dir, shots_per_address=max(16, args.verify_shots), salt="v166-official"
        )
        print(
            f"[v10_compiler_v169] OFFICIAL WINDOWS VERIFIER: status={official_ver.get('status')} "
            f"score={official_ver.get('score')} T={official_ver.get('toffoli_count')} "
            f"Q={official_ver.get('num_qubits')} rss={official_ver.get('peak_rss_mb')}MB",
            flush=True,
        )

    zip_sha = None
    if args.emit_zip and sub_npz_out is not None and tree_out is not None and is_full_family:
        zp = Path(args.emit_zip).resolve()
        assert zp.is_relative_to(g.WORK_DIR), f"Refusing to emit zip outside workdir: {zp}"
        zip_sha = emit_deterministic_zip(zp, sub_npz_out, tree_out, kmb_paths)
        print(f"[v10_compiler_v169] EMITTED best.zip -> {zp} sha256={zip_sha}", flush=True)

    total_exp = float(sum(r["meta"]["expected_one_way"] for r in records))
    score_info = None
    if shape_rbc is not None and is_full_family:
        max_q = family_ver["max_qubits"] if family_ver else 128
        score_info = compute_walk_score(shape_rbc, total_exp, args.lam, j=j, brot=7, max_angle_qubits=max_q)

    manifest = dict(
        compiler="v10_compiler_v169",
        input=str(inp),
        words_sha256=g.sha256_bytes(words.tobytes()),
        deadcell_summary=deadcell_summary,
        A=a, ns=(a - 1).bit_length(), num_angles=n_angles, J=j,
        selected_batches=selected,
        per_loader_ccx=[float(r["meta"]["expected_one_way"]) for r in records],
        total_expected_one_way=total_exp,
        records=records,
        family_verify=family_ver,
        official_verify=official_ver,
        emitted_zip=str(Path(args.emit_zip).resolve()) if zip_sha else None,
        emitted_zip_sha256=zip_sha,
        projected_score=score_info,
        elapsed_s=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(out_dir / "compile_manifest.json", manifest)
    print(f"[v10_compiler_v169] DONE! total_expected={total_exp:.2f} elapsed={manifest['elapsed_s']}s peak_rss={manifest['peak_rss_mb']}MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())


