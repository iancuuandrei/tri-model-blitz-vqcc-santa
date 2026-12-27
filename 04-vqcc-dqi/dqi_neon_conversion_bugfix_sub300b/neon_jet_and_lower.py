# SPDX-License-Identifier: Apache-2.0
"""Generate fresh local Karatsuba macros (i = -1 for F10, i = 1..7 for Hermite+top_trace),
apply them by exact operand bijection, and run fresh local IR lowering on terminal_return.

Note: i = 0 is omitted because Strike 2 (fused_converter) fused final_cells[0] directly into
fwalk UP at level i = 0 (saving -405 T over Karatsuba!).
All IR is generated locally from our own build; zero external circuits are read.
"""
from pathlib import Path
import inspect, json, re, sys
import post as p
from post import ROOT, K, ED, RT, MO, MF, dump, digest
from specialize import matches, bijection


def build_local_macros(folder):
    """Build local before/after Karatsuba macros for i in [-1, 1, 2, 3, 4, 5, 6, 7]."""
    import kickmix as km
    from instrumentation import toom12

    src = folder / 'conf_build/dqi_source/src/controller_work'
    runs = folder / 'fixed_input/runs'
    jet = runs / '20261119T035200Z-dqi-split-finish'
    block = runs / '20261118T033800Z-dqi-block-source'
    for d in [
        src / 'work/round2/milestone152/source',
        src / 'night_schedule',
        src / 'after_c5/arithmetic_t',
        src / 'night_c27/arithmetic',
        src / 'after_c5/extractor_width',
        jet, block,
        runs / '20261118T032100Z-dqi-outer-splice',
        runs / '20261117T214100Z-dqi-direct-bezout',
        runs / '20261117T184500Z-dqi-source-gauss',
    ]:
        s = str(d)
        if s not in sys.path:
            sys.path.insert(0, s)

    import field_tensor as ft, tower_inverse as tower
    from tower_inverse import apply_inplace_linear, rows_from_columns
    from quantum_reciprocal import xor_linear
    import gf24_nested_norm as A
    import terminal_jet_native as old
    from compact_finish import kmul, basis
    from quadratic import M, places, pad
    from source_maps import inverse, mv, transpose
    from types import SimpleNamespace

    terms = toom12()
    orig = ft.multiplication_tensor()

    def mul(b, left, right, target):
        active = tower.kernel(len(target))
        ft.accumulate_product(b, left, right, target, terms if active is orig else active)

    ns = dict(
        km=km, M=M, places=places, pad=pad, kmul=kmul, basis=basis,
        inverse=inverse, mv=mv, transpose=transpose,
        xor_product=mul, apply_inplace_linear=apply_inplace_linear,
        rows_from_columns=rows_from_columns, xor_linear=xor_linear,
        O=SimpleNamespace(A=A), lru_cache=__import__('functools').lru_cache,
    )
    for fn, start, stop in [
        ('emit_source.py', '@lru_cache(None)\ndef cols', '\ndef source_walk'),
        ('emit_finish_member.py', '@lru_cache(None)\ndef hroot', '\ndef final_cells'),
    ]:
        raw = (block / fn).read_text()
        exec(compile(raw[raw.index(start):raw.index(stop)], str(block / fn), 'exec'), ns)

    def joint(b, s, a, u, w, H, i):
        t = b.alloc_qubits(24)
        A.product(b, a, w, t, 2048)
        d = places[i].d
        c0, c1 = ns['trace_row'](i, 8)[0]
        ns['axpy'](b, t[:12], H, c0)
        ns['axpy'](b, t[12:], H, c1 ^ M.mul(c0, ns['shift_to_native'](d)))
        b.cx(s, a); b.cx(u, w)
        A.product(b, a, w, t, 2048)
        b.cx(u, w); b.cx(s, a)
        b.swap(w, t)
        m = b.alloc_bits(24); b.hmr(t, m); b.free(t)
        tv = A.make_record(b, m)
        tu = A.emit_prefix(b, s, u, 2048)
        b.cx(u, w)
        return tv, tu

    def hermite(i, fast):
        b = km.CircuitBuilder()
        a, s, u, w = [[b.create_quantum_register(12, f'{k}{j}') for j in range(2)] for k in ('a', 's', 'u', 'w')]
        H = b.create_quantum_register(12, 'H')
        if not fast:
            ns['top_trace'](b, a, w, H, i, 8)
        theta = ns['hroot'](i)
        ns['add_pair'](b, a, s, theta)
        ns['add_pair'](b, w, u, theta)
        ns['native_place'](b, [a, s, u, w], places[i].d)
        arg = (b, ns['flat'](s), ns['flat'](a), ns['flat'](u), ns['flat'](w))
        tv, tu = joint(*arg, H, i) if fast else old.prefix(ns, *arg)
        return b, [*tv.old_target_mask, *tu.old_target_mask]

    def border(fast):
        b = km.CircuitBuilder()
        p0, p1, d0, d1, hi = [b.create_quantum_register(12, s) for s in ('p0', 'p1', 'd0', 'd1', 'hi')]
        t = b.alloc_qubits(12)
        if fast:
            b.cx(hi, t); mul(b, p1, d1, hi); b.cx(hi, t)
            b.cx(p0, p1); b.cx(d0, d1)
            mul(b, p1, d1, t)
            b.cx(d0, d1); b.cx(p0, p1)
        else:
            mul(b, p1, d1, hi)
            mul(b, p0, d1, t)
            mul(b, p1, d0, t)
        b.swap(p1, t)
        m = b.alloc_bits(12); b.hmr(t, m); b.free(t)
        t = b.alloc_qubits(12)
        mul(b, p0, d0, t)
        if fast:
            b.cx(t, p1)
        b.swap(p0, t)
        n = b.alloc_bits(12); b.hmr(t, n); b.free(t)
        return b, [*m, *n]

    out = folder / 'jet'
    out.mkdir(exist_ok=True)
    records = {}
    for i in [-1, 1, 2, 3, 4, 5, 6, 7]:
        item = {}
        for fast in (False, True):
            b, m = border(fast) if i < 0 else hermite(i, fast)
            c = b.finish_circuit()
            name = ('after' if fast else 'before') + str(i)
            c.to_file(str(out / (name + '.kmb')), format='kmb')
            item[name] = dict(Q=c.num_qubits, T=c.operation_statistics().num_toffoli_like, ops=len(c), mask=[x.id for x in m])
        a, z = item.values()
        assert a['Q'] == z['Q'] and a['mask'] == z['mask']
        assert (a['T'], z['T']) == ((168, 126) if i < 0 else (336, 297))
        records[i] = item
    (out / 'interfaces.json').write_text(json.dumps(records, indent=2) + '\n')
    print('Built 8 fresh local Karatsuba macros (i = -1, 1..7)!', flush=True)
    return out


def apply_local_macros(raw_path, folder, macro_dir):
    k = K.read(str(raw_path))
    meta = json.loads((macro_dir / 'interfaces.json').read_text())
    raw = k.op_types.tobytes()
    found, macros = [], {}
    for i, rec in meta.items():
        a, z = rec.keys()
        left, right = [K.read(str(macro_dir / (s + '.kmb'))) for s in (a, z)]
        assert left.num_qubits == right.num_qubits and left.num_bits == right.num_bits
        macros[i] = (left, right)
        code = left.op_types.tobytes()
        for start in matches(raw, code):
            found.append((start, start + len(code), i))
    source = ED.Source(k)
    cases = []
    for a, z, i in sorted(found):
        if a < source.pos:
            continue
        old, new = macros[i]
        m = bijection(old, source, a, z)
        if not m:
            continue
        q, b = m
        assert set(q) == set(range(old.num_qubits)) and set(b) == set(range(old.num_bits))
        def mapping(match):
            kind, j = match.groups()
            return kind + str((q if kind == 'q' else b)[int(j)])
        view = K.Decoder(new)
        text = '; '.join(re.sub(r'([qb])(\d+)', mapping, view.text(j)) for j in range(len(new.op_types)))
        cases.append((a, z, i, text))
    assert sorted(int(c[2]) for c in cases) == [-1, 1, 2, 3, 4, 5, 6, 7], [(c[2], c[0], c[1]) for c in cases]
    script = '\n'.join(f'replace {a}:{z} => {body}' for a, z, i, body in cases) + '\n'
    dest = folder / 'local/jet.kmb'
    dest.parent.mkdir(exist_ok=True)
    dest.with_suffix('.qed').write_text(script)
    ED.edit_file(raw_path, script, dest)
    before = json.loads(raw_path.with_suffix('.resources.json').read_text())
    after = p.ledger(dest, folder)
    deltas = {old['stage']: old['static_T'] - new['static_T'] for old, new in zip(before['stages'], after, strict=True) if old['static_T'] != new['static_T']}
    assert deltas == {'terminal': 42, 'converter': 273}, deltas
    dump(folder / 'jet.json', dict(input=before['sha256'], output=digest(dest), bindings=[(a, z, i) for a, z, i, _ in cases], savings=deltas))
    print('Applied Karatsuba macros cleanly:', deltas, flush=True)
    return dest


def lower_terminal_return(folder):
    D = folder / 'local'
    D.mkdir(exist_ok=True)
    sys.path.insert(0, str(folder / 'code'))
    import retain, andmerge

    raw = folder / 'full.kmb'
    assert (folder / 'fusion_counts.json').exists()
    p.ledger(raw, folder)
    macro_dir = build_local_macros(folder)
    raw = apply_local_macros(raw, folder, macro_dir)

    # Conservative unknown inputs at stage boundary
    source = inspect.getsource(retain.scan)
    old_line = 'for q in regq: h[q] = rnd(64)'
    assert source.count(old_line) == 1
    exec(compile(source.replace(old_line, 'for i in range(889): h["q"+str(i)] = rnd(64)'), '<unknown>', 'exec'), vars(retain))

    def project(path, view):
        k = K.read(str(path))
        report = json.loads(path.with_suffix('.resources.json').read_text())
        r = next(i for i in report['stages'] if i['stage'] == 'terminal_return')
        qnames = [' q' + str(i) for i in range(k.num_qubits)]
        pos = []
        with view.open('w', newline='\n') as f:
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

    def edit(path, dst, pos, repl, post):
        edits = []
        for j, body in sorted(repl.items()):
            i = pos[j]; assert i >= 0
            edits.append(f'replace {i} => ' + '; '.join(x.strip() for x in body) if body else f'delete {i}')
        for j, body in sorted(post.items()):
            assert pos[j] >= 0
            edits.append(f'insert {pos[j] + 1} => ' + '; '.join(x.strip() for x in body))
        if not edits: return path
        script = '\n'.join(edits) + '\n'
        dst.with_suffix('.qed').write_text(script)
        ED.edit_file(path, script, dst)
        p.ledger(dst, folder)
        return dst

    view = D / 'raw.view'
    pos, bits = project(raw, view)
    reg = retain.read_registers(view)
    assert len(reg) == 840
    occ, idle, n = retain.scan(view, reg)
    assert n == len(pos)
    repl, extra, st = retain.plan(occ, idle, bits, n_lines=n, extra=[], max_hops=8)
    print('retention:', st, flush=True)
    log = dict(source=digest(raw), region='terminal_return', retain=st)
    path = edit(raw, D / 'retained.kmb', pos, repl, extra)

    a = D / 'retained.view'
    pos, _ = project(path, a)
    chosen, cen = andmerge.plan(a)
    out = D / 'merged.view'
    removed = andmerge.apply(a, chosen, out)
    sizes = {j: (3 if (cls, role) in [('t2free', 1), ('t1free', 2)] else 0)
             for p1, p2, cls in chosen for j, role in ((p1, 1), (p2, 2))}
    amap = {}
    with out.open() as f:
        j = 0
        for index in sorted(sizes):
            for _ in range(index - j): next(f)
            amap[index] = [next(f) for _ in range(sizes[index])]
            j = index + 1
    path = edit(path, D / 'merged.kmb', pos, amap, {})
    log.update(merged=removed, census=cen)
    print('andmerge removed:', removed, flush=True)

    def region():
        return next(r for r in json.loads(path.with_suffix('.resources.json').read_text())['stages'] if r['stage'] == 'terminal_return')

    stat, rows = p.measure_runs(path, [region()])
    log['measure_first'] = stat
    if rows:
        rec = MF.apply_rewrite(str(path), str(D / 'first.kmb'), rows)
        dump(D / 'first.json', rec)
        path = D / 'first.kmb'
        p.ledger(path, folder)
    k = K.read(str(path))
    r = region()
    hits = RT.analyse(k, r['start'], r['stop'])['sites']
    selected, skip = MO.select(k, hits)
    lines, bits_mo = MO.edit_lines(selected, k.num_bits)
    log['measure_out'] = dict(selected=len(selected), excluded=dict(skip), bits=bits_mo)
    if bits_mo:
        ED.edit_file(path, '\n'.join(lines) + '\n', D / 'out.kmb')
        path = D / 'out.kmb'
        p.ledger(path, folder)
    log.update(selected=path.relative_to(ROOT).as_posix(), sha256=digest(path))
    dump(folder / 'lowering.json', log)
    print('LOWERED FINAL:', log, flush=True)


if __name__ == '__main__':
    lower_terminal_return(ROOT / sys.argv[1])
