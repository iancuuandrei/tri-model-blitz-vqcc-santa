# SPDX-License-Identifier: Apache-2.0
"""Grand-Unified v2 fresh local Karatsuba macros (i = -1, 1..7) + multi-stage conservative IR lowering.

Applies:
  1. Fresh locally generated Karatsuba macros (i = -1 for F10, i = 1..7 for Hermite+top_trace),
     matched by exact operand bijection (-42 T terminal, -273 T converter = -315 T).
  2. Fresh conservative local IR lowering (retain, andmerge, measure_first, measure_out) with
     all incoming ancilla wires modeled as distinct unknown inputs at every stage boundary,
     applied cleanly to: terminal_return, terminal, extract, extract_return, converter, converter_return.
Zero external circuits are read; all IR and rewrites are generated locally from this build.
"""
from pathlib import Path
import inspect, json, re, sys
import post as p
from post import ROOT, K, ED, RT, MO, MF, dump, digest
from specialize import matches, bijection
from neon_jet_and_lower import build_local_macros, apply_local_macros


def lower_stages(folder, stages=('terminal_return', 'terminal', 'extract', 'extract_return', 'converter', 'converter_return')):
    D = folder / 'local'
    D.mkdir(exist_ok=True)
    sys.path.insert(0, str(folder / 'code'))
    import retain, andmerge

    raw = folder / 'full.kmb'
    assert (folder / 'fusion_counts.json').exists()
    p.ledger(raw, folder)
    macro_dir = build_local_macros(folder)
    path = apply_local_macros(raw, folder, macro_dir)

    # Conservative unknown inputs at stage boundaries (never assumes incoming ancillas are |0>!)
    source = inspect.getsource(retain.scan)
    old_line = 'for q in regq: h[q] = rnd(64)'
    assert source.count(old_line) == 1
    exec(compile(source.replace(old_line, 'for i in range(889): h["q"+str(i)] = rnd(64)'), '<unknown>', 'exec'), vars(retain))

    def get_region(cur_path, stage_name):
        report = json.loads(cur_path.with_suffix('.resources.json').read_text())
        return next(r for r in report['stages'] if r['stage'] == stage_name)

    def project(cur_path, stage_name, view):
        k = K.read(str(cur_path))
        r = get_region(cur_path, stage_name)
        qnames = [' q' + str(i) for i in range(k.num_qubits)]
        pos = []
        with view.open('w', newline='\n', buffering=1 << 20) as f:
            for i in sorted(p.LA.register_qubits(k)):
                f.write('APPEND_TO_REGISTER q%d r0\n' % i)
                pos.append(-1)
            for i, t, qs in RT.ops_stream(k, r['start'], r['stop']):
                if t == K.PUSH_CONDITION: s = 'PUSH_CONDITION b0'
                elif t == K.POP_CONDITION: s = 'POP_CONDITION'
                elif qs is not None:
                    which = qs if t & 48 != 16 else (qs,)
                    s = K.NAMES[t & 127] + ''.join(qnames[q] for q in which) + (' b0' if t & 64 else '') + (' if b0' if t & 128 else '')
                else: continue
                f.write(s + '\n')
                pos.append(i)
        return pos, k.num_bits

    def edit(cur_path, dst, pos, repl, post):
        edits = []
        for j, body in sorted(repl.items()):
            i = pos[j]; assert i >= 0
            edits.append(f'replace {i} => ' + '; '.join(x.strip() for x in body) if body else f'delete {i}')
        for j, body in sorted(post.items()):
            assert pos[j] >= 0
            edits.append(f'insert {pos[j] + 1} => ' + '; '.join(x.strip() for x in body))
        if not edits:
            return cur_path, 0
        script = '\n'.join(edits) + '\n'
        dst.with_suffix('.qed').write_text(script)
        before_T = json.loads(cur_path.with_suffix('.resources.json').read_text())['static_T']
        ED.edit_file(cur_path, script, dst)
        p.ledger(dst, folder)
        after_T = json.loads(dst.with_suffix('.resources.json').read_text())['static_T']
        return dst, before_T - after_T

    stage_logs = {}
    for st_name in stages:
        print(f'\n--- Local lowering stage: {st_name} ---', flush=True)
        s_log = {}
        # 1. retain (max_hops=8)
        view = D / f'{st_name}_raw.view'
        pos, bits = project(path, st_name, view)
        reg = retain.read_registers(view)
        assert len(reg) == 840
        occ, idle, n = retain.scan(view, reg)
        assert n == len(pos)
        repl, extra, st = retain.plan(occ, idle, bits, n_lines=n, extra=[], max_hops=8)
        path, dt_ret = edit(path, D / f'{st_name}_ret.kmb', pos, repl, extra)
        view.unlink(missing_ok=True)
        s_log['retain'] = dict(saved_T=dt_ret, stats=st)
        print(f'  [{st_name}] retain saved {dt_ret} T ({st})', flush=True)

        # 2. andmerge
        aview = D / f'{st_name}_and.view'
        pos, _ = project(path, st_name, aview)
        chosen, cen = andmerge.plan(aview)
        if chosen:
            mview = D / f'{st_name}_merged.view'
            removed = andmerge.apply(aview, chosen, mview)
            sizes = {j: (3 if (cls, role) in [('t2free', 1), ('t1free', 2)] else 0)
                     for p1, p2, cls in chosen for j, role in ((p1, 1), (p2, 2))}
            amap = {}
            with mview.open() as f:
                j = 0
                for index in sorted(sizes):
                    for _ in range(index - j): next(f)
                    amap[index] = [next(f) for _ in range(sizes[index])]
                    j = index + 1
            path, dt_am = edit(path, D / f'{st_name}_am.kmb', pos, amap, {})
            mview.unlink(missing_ok=True)
        else:
            removed, dt_am = 0, 0
        aview.unlink(missing_ok=True)
        s_log['andmerge'] = dict(removed=removed, saved_T=dt_am, census=cen)
        print(f'  [{st_name}] andmerge saved {dt_am} T (removed={removed})', flush=True)

        # 3. measure_first
        reg_info = get_region(path, st_name)
        stat_mf, rows_mf = p.measure_runs(path, [reg_info])
        dt_mf = 0
        if rows_mf:
            before_T = json.loads(path.with_suffix('.resources.json').read_text())['static_T']
            mf_dst = D / f'{st_name}_mf.kmb'
            rec_mf = MF.apply_rewrite(str(path), str(mf_dst), rows_mf)
            dump(D / f'{st_name}_mf.json', rec_mf)
            path = mf_dst
            p.ledger(path, folder)
            dt_mf = before_T - json.loads(path.with_suffix('.resources.json').read_text())['static_T']
        s_log['measure_first'] = dict(saved_T=dt_mf, stats=stat_mf)
        print(f'  [{st_name}] measure_first saved {dt_mf} T', flush=True)

        # 4. measure_out
        k = K.read(str(path))
        reg_info = get_region(path, st_name)
        hits = RT.analyse(k, reg_info['start'], reg_info['stop'])['sites']
        selected, skip = MO.select(k, hits)
        lines, bits_mo = MO.edit_lines(selected, k.num_bits)
        dt_mo = 0
        if bits_mo:
            before_T = json.loads(path.with_suffix('.resources.json').read_text())['static_T']
            mo_dst = D / f'{st_name}_mo.kmb'
            ED.edit_file(path, '\n'.join(lines) + '\n', mo_dst)
            path = mo_dst
            p.ledger(path, folder)
            dt_mo = before_T - json.loads(path.with_suffix('.resources.json').read_text())['static_T']
        s_log['measure_out'] = dict(selected=len(selected), saved_T=dt_mo, bits=bits_mo)
        print(f'  [{st_name}] measure_out saved {dt_mo} T (selected={len(selected)})', flush=True)
        stage_logs[st_name] = s_log

    # Copy/promote final lowered circuit to D / 'out.kmb' and clean up intermediate stage kmb copies!
    final_out = D / 'out.kmb'
    if path != final_out:
        import shutil
        shutil.copy2(path, final_out)
        p.ledger(final_out, folder)
    # Remove intermediate .kmb files inside D to keep disk clean (keep jet.kmb + out.kmb)
    for f_kmb in D.glob('*.kmb'):
        if f_kmb.name not in ('out.kmb', 'jet.kmb'):
            f_kmb.unlink(missing_ok=True)
    rep = json.loads(final_out.with_suffix('.resources.json').read_text())
    log = dict(
        selected=final_out.relative_to(ROOT).as_posix(),
        sha256=digest(final_out),
        Q=rep['Q'],
        static_T=rep['static_T'],
        stages=stage_logs,
    )
    dump(folder / 'lowering.json', log)
    print(f'\nFINAL LOWERED GRAND-UNIFIED V2: Q={rep["Q"]}, static_T={rep["static_T"]}, sha256={log["sha256"]}', flush=True)


if __name__ == '__main__':
    lower_stages(ROOT / sys.argv[1])
